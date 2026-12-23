"""Pure Claim qualification and temporal selection; no adapters, SQL or models."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import date, datetime
from difflib import SequenceMatcher
from functools import partial
from typing import Any, cast

from ..contracts import (
    VALUE_FREE_KINDS,
    Basis,
    ClaimProposal,
    ContractError,
    Origin,
    SourcePrincipal,
    nfkc_letters_and_digits,
    proposal_value_in_evidence,
    utc_timestamp,
    verified_human_principal_ref,
)
from .candidate_lifecycle import is_self_subject, normalize_subject_token
from .claim_denial import DENIAL_REASON as DENIAL_REASON
from .claim_denial import DENIED_REASON as DENIED_REASON
from .claim_denial import NOT_A_VALUE_REASON as NOT_A_VALUE_REASON
from .claim_denial import Denial as Denial
from .claim_denial import _negation, is_denial
from .claim_denial import negates as negates
from .claim_denial import read_denial as read_denial
from .evidence_support import (
    EVIDENCE_INSUFFICIENT_REASON,
    SupportVerdict,
    is_nine_key_verdict,
    is_settled_intention,
    polarity_preserved,
    positioned,
    stored_wording,
    support_verdict,
)
from .fact_actions import ClaimDraft, EvidenceReference
from .fact_evidence import _CJK_NEGATION_RE, _LATIN_NEGATION_RE, evidence_supports_claim, evidence_supports_relation
from .fact_identity import (
    FACT_REPLACEMENT,
    fact_frame,
    functional_predicate,
    functional_predicate_labels,
    member_predicate,
    normalize_fact_component,
)
from .fact_temporal_semantics import classify_durable_state_clause
from .source_qualification import (
    _LEADING_DURABLE_ADVERB,
    AUTHORITY_QUESTION,
    CLAUSE_BREAK,
    CONDITIONAL,
    FORWARDED_HEADER,
    POLARITY,
    RELATIVE_SCOPE,
    UNASSERTED_UNCERTAINTY,
    _condition_text,
    asserted_marker,
    attributed_to_another,
    bound_literal,
    condition_in_sentence,
    condition_supports_value,
    in_fenced_or_blockquoted_text,
    in_host_pasted_block,
    in_pasted_text,
    in_transcript_speaker_block,
    is_single_sentence,
    is_transient_request,
    literal_spans,
    preserves_qualifiers,
    self_report_bound,
    without_topic_particle,
)
from .subject_binding import fold_subject_text, neighbourhood_binds
from .written_dates import names_day, names_year


@dataclass(frozen=True)
class RootEvidence:
    """One source revision, with turn context verified by the transaction when available."""

    ref: str
    revision: int
    origin: Origin
    original_origin: str | None
    content: str
    occurred_at: str | None
    capture_state: str
    session_id: str
    import_verified: bool = False
    capture_gaps: tuple[str, ...] = ()
    source_principal: SourcePrincipal | None = None
    turn_context: str | None = None
    turn_opener: tuple[str, int] | None = None


@dataclass(frozen=True)
class Qualification:
    state: str
    basis: Basis
    reason: str


@dataclass(frozen=True)
class ClaimVersion:
    ref: str
    revision: int
    current_revision: int
    scope_id: str
    project_id: str | None
    branch_id: str | None
    payload: ClaimProposal
    state: str
    basis: Basis
    reason: str
    valid_from: str | None
    valid_to: str | None
    recorded_from: str
    recorded_to: str | None
    replaces_revision: int | None
    conflict_revisions: tuple[int, ...]
    suppressed: bool = False
    importance: int = 3
    pinned: bool = False
    base_importance: int = 3


def persisted_claim_payload(proposal):
    """Keep salience metadata outside the version payload and replay identity."""
    return {key: value for key, value in proposal.items() if key != "importance"}


def canonical_time(value: str | None) -> str | None:
    return None if value is None else utc_timestamp(value)


def claim_slot(scope_id: str, project_id: str | None, branch_id: str | None, proposal: ClaimProposal) -> str:
    """Hash a slot within its audience, including the value for additive relations."""
    subject, predicate, relation = proposal["subject"], proposal["predicate"], proposal.get("alias")
    if proposal["kind"] == "alias" and predicate.startswith("entity_identity:") and relation is not None:
        subject = relation["name"]
    identity = [
        scope_id,
        project_id,
        branch_id,
        proposal["kind"],
        subject,
        predicate,
        sorted(set(proposal["conditions"])),
    ]
    if proposal["kind"] == "fact":
        member = member_predicate(predicate)
        identity[5] = functional_predicate(predicate) or member or predicate
        if member is not None:
            identity.append(normalize_fact_component(proposal["value_text"], max_chars=2048, allow_empty=True))
    return hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


#: Kinds whose claims state one value for a subject's relation.  Which of them an extraction reads a statement as
#: varies from one message to the next ("we launch on March 3": a fact, then a decision), so a value's slot is looked
#: for among all four (``slot_kinds``).  A claim's own kind never changes.
STATED_VALUE_KINDS = frozenset({"fact", "preference", "constraint", "decision"})


def slot_kinds(kind: str) -> frozenset[str]:
    """The kinds under which a claim of ``kind`` may already hold its slot's value."""
    return STATED_VALUE_KINDS if kind in STATED_VALUE_KINDS else frozenset({kind})


def slot_reading(payload) -> tuple[frozenset[str], str, tuple[str, ...]]:
    """Normalized slot reading used to nominate same-slot merge candidates."""
    frame = fact_frame(payload["subject"], payload["predicate"])
    if payload["kind"] == "fact" and member_predicate(payload["predicate"]) is not None:
        frame += "\x1f" + normalize_fact_component(payload["value_text"], max_chars=2048, allow_empty=True)
    return slot_kinds(payload["kind"]), frame, tuple(sorted(set(payload["conditions"])))


_ASSERTION_FIELDS = tuple(
    (
        "kind subject predicate value_text conditions statement_kind "
        "valid_from valid_to occurred_at procedure intention alias"
    ).split()
)


def same_assertion(left: ClaimProposal, right: ClaimProposal) -> bool:
    return all(
        (sorted(set(left[k])) == sorted(set(right[k]))) if k == "conditions" else left.get(k) == right.get(k)
        for k in _ASSERTION_FIELDS
    )


def statement_key(payload):
    """Canonical assertion content, excluding evidence, for dependency comparisons."""
    value = {key: payload.get(key) for key in _ASSERTION_FIELDS}
    for key in ("subject", "predicate", "value_text"):
        value[key] = normalize_fact_component(value[key], max_chars=2048, allow_empty=True)
    value["conditions"] = sorted(set(value["conditions"] or ()))
    for key in ("valid_from", "valid_to", "occurred_at"):
        value[key] = canonical_time(value[key])
    if value["kind"] in {"fact", "preference", "constraint", "decision", "observation"}:
        for key in ("statement_kind", "occurred_at", "procedure", "intention", "alias"):
            value.pop(key, None)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


_HYPOTHETICAL = re.compile(r"假设|假如|设想|虚构|假定|\b(?:suppose|hypothetic|fictional|what if)\b", re.I)
_UNDECIDED = re.compile(r"先不要定|还[没未]决定|尚未确定|没有决定|待定|\b(?:not decided|undecided)\b", re.I)
_ASSISTANT_UNCERTAINTY = re.compile(
    r"可能|大概|也许|猜测|不确定|待确认|我先查|我去查|正在查|试一下|试试看|"
    r"\b(?:maybe|perhaps|probably|might\s+be|let\s+me\s+check)\b",
    re.I,
)
_PERSONAL_SUBJECT = re.compile(
    r"^(?:principal:|unresolved-source:|我(?:的|本人|自己|$)|你(?:的|本人|自己|$)|"
    r"本人|用户(?:的|本人|$)|当前用户|机主|(?:the )?(?:current[\s_-]+user|user|owner)\b|"
    r"(?:i|me|my|myself|you|your|yourself)(?:\s|$))",
    re.I,
)
_QUOTED_OTHER = re.compile(r"不是我的|不是我本人|客户原文|\b(?:not my preference|customer said)\b", re.I)
_LIMIT = re.compile(r"只限|仅限|本次|这次|今天|未授权|除非|\b(?:only this|this time|unless|without permission)\b", re.I)
_ROLE_ECHO = re.compile(r"^\s*(?:user|assistant|system)(?:\s*：\s*|\s*:\s+)\S", re.I)
_ACCEPTANCE = re.compile(
    r"认可|验收通过|按这个方法|就按这样|这个方法[很好对可]|\b(?:accept|approved|use this method)\b", re.I
)
_COMPLETION = re.compile(r"已经完成|已完成|检查完成|完成了|\b(?:completed|finished|done)\b", re.I)
_CANCELLATION = re.compile(r"取消|撤销|作废|\b(?:cancel|revoke|withdraw)\b", re.I)
_NEGATED_COMPLETION = re.compile(r"未完成|没[有]?完成|尚未完成|提醒|\b(?:not done|not completed|remind)\b", re.I)
_NEGATION = re.compile(r"不是|并非|没有|未曾|不喜欢|讨厌|\b(?:not|never|dislike)\b", re.I)


def evidence_refs(proposal: ClaimProposal) -> tuple[str, ...]:
    refs = [f"{s['source_ref']}@{s['source_revision']}" for s in proposal["evidence_spans"]]
    refs.extend((proposal.get("intention") or {}).get("state_evidence_refs", ()))
    refs.extend((proposal.get("procedure") or {}).get("counterexample_refs", ()))
    return tuple(dict.fromkeys(refs))


def verified_human_ref(root: RootEvidence) -> str | None:
    return verified_human_principal_ref(root.source_principal)


def _unresolved_subject(proposal: ClaimProposal, roots: tuple[RootEvidence, ...]) -> str:
    keys = {(s["source_ref"], s["source_revision"]) for s in proposal["evidence_spans"]}
    refs = sorted(f"{r.ref}@{r.revision}" for r in roots if (r.ref, r.revision) in keys)
    return "unresolved-source:" + hashlib.sha256(json.dumps(refs, separators=(",", ":")).encode()).hexdigest()


# An activity can frame a self-report on either side of 我. Bare activities do
# not absorb noun suffixes, so 我工作室 cannot establish the author's preference.
_SELF_OCCASION = (
    r"(?:(?:工作|上班|下班|(?:下班)?回家|出门|开车)(?:时|前|后)?"
    r"|(?:在|坐|乘|写|做|去|到)[^，,;；。!?！？\n的说称问告]{1,8}?)"
)
_FRAMED_PERSONAL_PREFERENCE = re.compile(
    rf"^\s*(?:(?:{_SELF_OCCASION})?我(?:{_SELF_OCCASION})?(?:也|更|还是|通常|一般)*"
    r"(?:喜欢|偏好|习惯|选择)(?P<value>[^，,;；。!?！？\n]+)"
    r"|(?:以后|今后|从现在起)(?:请)?(?:别|不要)(?:再)?(?:给|替|帮)我[^，,;；。!?！？\n]+"
    r"|(?:please\s+)?[a-z]+\s+me\s+[^.;!?\n]*\bonly\s+(?:when|if)\s+[^.;!?\n]+)",
    re.I,
)


def pasted_claim_evidence(content: str, quote: str, *, start: int | None = None, end: int | None = None) -> bool:
    """Read forwarding and quotation boundaries before isolating the cited sentence."""
    return FORWARDED_HEADER.match(content) is not None or in_pasted_text(content, quote, start=start, end=end)


def _one_off_preference_choice(text: str) -> bool:
    """Distinguish a completed or destination-specific choice from a standing preference."""
    report = re.search(r"(?:^|[，,])\s*我([^，,;；。!?！？\n]*?)(喜欢|偏爱|偏好|习惯|选择)(了)?", text)
    if report is None or report[2] != "选择":
        return False
    occ = report[1].strip()
    return bool(report[3]) or (
        occ.startswith(("去", "到")) and not re.search(r"(?:的时候|时|通常|一般|总是|一向)(?:就|都)?$", occ)
    )


def _framed_personal_preference(text: str, value: str) -> bool:
    """Read a situated self-report or standing direction whose value is in the same clause."""
    if (
        attributed_to_another(text)
        or uncertain_turn_outcome(text)
        or _one_off_preference_choice(text)
        or "?" in text
        or "？" in text
    ):
        return False
    report = _FRAMED_PERSONAL_PREFERENCE.match(text)
    return report is not None and bound_literal(report["value"] or report[0], value)


def bind_claim_subject(
    proposal: ClaimProposal,
    roots: tuple[RootEvidence, ...],
    *,
    stored: bool = False,
    semantic_support: bool = False,
    verdict: SupportVerdict | None = None,
    nominate_only: bool = False,
) -> tuple[ClaimProposal, bool, str | None]:
    """Bind a first-person model label to C1 evidence, or isolate it safely."""
    span_keys = {(span["source_ref"], span["source_revision"]) for span in proposal["evidence_spans"]}
    relevant = tuple(r for r in roots if (r.ref, r.revision) in span_keys and effective_origin(r) == "human_direct")
    all_human_direct = bool(proposal["evidence_spans"]) and span_keys <= {(r.ref, r.revision) for r in relevant}
    written = stored and all_human_direct and {verified_human_ref(r) for r in relevant} == {proposal["subject"]}
    subj_norm = normalize_subject_token(proposal["subject"])
    if subj_norm.startswith("principal:") and not written:
        return proposal, False, "subject_not_bound"
    if not is_self_subject(subj_norm) and not written:
        return proposal, False, None
    bound = deepcopy(proposal)

    def fail(reason: str):
        bound["subject"] = _unresolved_subject(proposal, roots)
        return bound, False, reason

    direct_spans = [
        (r, s)
        for r in relevant
        for s in proposal["evidence_spans"]
        if (s["source_ref"], s["source_revision"]) == (r.ref, r.revision)
    ]
    nine_key = is_nine_key_verdict(verdict)
    pasted = any(
        _span_in_transcript_container(r.content, s)
        if nine_key
        else pasted_claim_evidence(r.content, s["quote"], start=s.get("start"), end=s.get("end"))
        for r, s in direct_spans
    )
    if pasted or (verdict is not None and verdict.attribution in {"third_party", "quoted_or_example"}):
        return fail("other_speaker")
    if (
        not nine_key
        and proposal["kind"] == "preference"
        and any(_one_off_preference_choice(evidence_span_context(r.content, s)) for r, s in direct_spans)
    ):
        return fail("preference_choice_not_durable")
    verdict_author_bound = (
        semantic_support
        and all_human_direct
        and (
            nominate_only
            or (
                verdict is not None
                and verdict.state == "supported"
                and verdict.attribution == "author"
                and verdict.scope in {"durable", "conditional"}
            )
        )
    )

    def author_report(root):
        spans, kind = [s for r, s in direct_spans if r is root], proposal["kind"]
        cited = "\n".join(evidence_span_context(root.content, s) for s in spans)
        val = proposal["value_text"]
        if self_report_bound(cited, spans[0]["quote"] if semantic_support else val, kind=kind):
            return True
        return kind == "preference" and (
            (
                all_human_direct
                and len(spans) == 1
                and not attributed_to_another(root.content)
                and _framed_personal_preference(cited, val)
            )
            or any(
                self_report_bound(root.content, val, kind=kind, opening_evidence=(s["start"], s["end"]))
                for s in spans
                if "start" in s and "end" in s
            )
        )

    if not relevant or (not verdict_author_bound and not any(author_report(r) for r in relevant)):
        return fail("subject_not_bound")
    principals = tuple(verified_human_ref(r) for r in relevant)
    if any(p is None for p in principals):
        return fail("source_identity_unresolved")
    if len(unique := set(principals)) != 1:
        return fail("source_identity_conflict")
    bound["subject"] = next(iter(unique))
    return bound, True, None


def effective_origin(root: RootEvidence) -> str:
    return (
        (root.original_origin or "origin_unknown")
        if root.origin == "imported" and root.import_verified
        else ("origin_unknown" if root.origin == "imported" else root.origin)
    )


def _explicit_calendar_grounded(stamp: datetime, text: str, source_time: datetime | None) -> bool:
    """Whether ``text`` writes the calendar date of ``stamp``, or its year when it is the first instant of one."""
    timed = bool(stamp.hour or stamp.minute or stamp.second)
    # A stamp with a time of day may fall on the neighbouring date where it was said; the calendar's own first and last
    # day ("9999-12-31T23:59:59Z" for no end) have only one neighbour.
    number = stamp.toordinal()
    days = (number - 1, number, number + 1) if timed else (number,)
    said_on = source_time.date() if source_time is not None else None
    if any(
        names_day(text, date.fromordinal(day), said_on=said_on)
        for day in days
        if date.min.toordinal() <= day <= date.max.toordinal()
    ):
        return True
    return not timed and (stamp.month, stamp.day) == (1, 1) and names_year(text, stamp.year)


def grounded_time(value: str | None, roots: tuple[RootEvidence, ...]) -> bool:
    if value is None:
        return True
    if (canonical_value := canonical_time(value)) is None:
        return False
    stamp = datetime.fromisoformat(canonical_value)
    midnight = not (stamp.hour or stamp.minute or stamp.second or stamp.microsecond)
    for root in roots:
        source_iso = canonical_time(root.occurred_at) if root.occurred_at is not None else None
        if source_iso == canonical_value:
            return True
        st = datetime.fromisoformat(source_iso) if source_iso is not None else None
        if _explicit_calendar_grounded(stamp, root.content, st) or (
            st is not None
            and midnight
            and (st.date() == stamp.date() or ("只限今天" in root.content and (stamp.date() - st.date()).days == 1))
        ):
            return True
    return False


_SIMPLE_SENTENCE_BREAK = re.compile(r"[。！？!?;；\n]")
_ASSERTION_BREAK = re.compile(r"[。！？!?;；\n]|\\[nrt]")
_CLAIM_SENTENCE_BREAK = re.compile(r"[。！？!?;；\n]|(?<=\.)(?=\s)")


def _include_colon_header(content: str, left: int, break_re: re.Pattern[str], *, strip_spaces: bool = False) -> int:
    prefix = content[:left].rstrip()
    if prefix.endswith((":", "：")):
        left = max((m.end() for m in break_re.finditer(prefix)), default=0)
        if strip_spaces:
            while left < len(content) and content[left] in " \t":
                left += 1
    return left


def _quote_contexts(
    content: str, quote: str, break_re: re.Pattern[str], *, colon_header: bool, strict_limit: bool
) -> list[str]:
    trimmed = quote.rstrip(" \t\r\"“”’'")
    breaks = list(break_re.finditer(trimmed))
    closes = bool(breaks) and breaks[-1].end() == len(trimmed)
    contexts, start = [], 0
    for _ in range(128):
        if (at := content.find(quote, start)) < 0:
            break
        left = max((m.end() for m in break_re.finditer(content, 0, at)), default=0)
        end = at + len(quote)
        right = end if closes else (after.end() if (after := break_re.search(content, end)) else len(content))
        if colon_header:
            left = _include_colon_header(content, left, break_re)
        contexts.append(content[left:right])
        start = at + max(1, len(quote))
    if strict_limit and content.find(quote, start) >= 0:
        raise ContractError("DERIVATION_INVALID", "ambiguous_quote_locations")
    return contexts


def evidence_context(content: str, quote: str) -> str:
    """Include the quote's sentence and any colon header so trimming cannot discard negation."""
    return "\n".join(
        dict.fromkeys(_quote_contexts(content, quote, _SIMPLE_SENTENCE_BREAK, colon_header=True, strict_limit=True))
    )


def assertion_clause(content: str, quote: str) -> str:
    """Return the quote's assertion clause, treating escaped line breaks as boundaries."""
    clauses = _quote_contexts(content, quote, _ASSERTION_BREAK, colon_header=False, strict_limit=False)
    return "\n".join(dict.fromkeys(clauses)) if clauses else quote


#: Statement kinds that state no value of their slot; qualification keeps them proposed (``statement_not_asserted``).
UNASSERTED_STATEMENTS = frozenset({"request", "proposal", "hypothetical", "quotation", "fictional", "unknown"})
HUMAN_ONLY_KINDS = frozenset({"preference", "constraint", "decision", "intention", "alias"})
#: Stated kinds whose literal frame proves a property, not the person's own attitude, choice or requirement.
SEMANTIC_STATED_KINDS = STATED_VALUE_KINDS & HUMAN_ONLY_KINDS
#: Origins a cited root may lend authority from; ``_authority`` needs one of them.
AUTHORITY_ORIGINS = ("human_direct", "tool_observation", "external_document")
# Stored outcomes still use this reason when ordered against later evidence.
VERIFIED_TURN_REASON = "verified_turn_outcome"
REPLACED_MEMBER_REASON = "explicit_member_replacement"
_POLARITY_KINDS = frozenset({"fact", "preference", "constraint", "decision"})


def requires_human_evidence(proposal) -> bool:
    """Reserve governance and personal subjects for first-hand human sources."""
    subject = normalize_subject_token(proposal.get("subject")).casefold()
    return proposal.get("kind") in HUMAN_ONLY_KINDS or bool(
        is_self_subject(subject) or _PERSONAL_SUBJECT.match(subject)
    )


def accepts_turn_outcome(proposal) -> bool:
    """Allow reply context for objective candidates and ordering stored outcomes."""
    return proposal.get("kind") in {"fact", "procedure"} and not requires_human_evidence(proposal)


def uncertain_turn_outcome(text: str) -> bool:
    """Detect a tentative or unfinished report in the cited assertion context."""
    return any(
        pattern.search(text) for pattern in (_HYPOTHETICAL, _UNDECIDED, UNASSERTED_UNCERTAINTY, _ASSISTANT_UNCERTAINTY)
    )


@dataclass(frozen=True)
class _Cited:
    """One proposal paired with its narrowed complete roots and partitioned authority sets."""

    proposal: ClaimProposal
    roots: tuple[RootEvidence, ...]
    quoted: str
    asserted: str
    cited_spans: tuple[tuple[str, str], ...]
    source_text: str
    human: tuple[RootEvidence, ...]
    observed: tuple[RootEvidence, ...]
    documents: tuple[RootEvidence, ...]
    subject_bound: bool
    explicit_attribute_correction: bool
    sentences: tuple[str, ...] = ()
    pasted_block: bool = False

    @property
    def kind(self) -> str:
        return self.proposal["kind"]

    @property
    def subject(self) -> str:
        return self.proposal["subject"]


def _span_range(content: str, span: Mapping[str, Any]) -> tuple[int, int]:
    """The offsets of ``span`` in ``content``; both are -1 when its quote is not there."""
    quote = span.get("quote") or ""
    start = span["start"] if "start" in span else (content.rfind(quote) if quote else -1)
    return start, span["end"] if "end" in span else (start + len(quote) if start >= 0 else -1)


def _span_in_host_paste(content: str, span: Mapping[str, Any]) -> bool:
    """Whether the host itself marked ``span`` as pasted."""
    return in_host_pasted_block(content, *_span_range(content, span))


def _span_in_transcript_container(content: str, span: Mapping[str, Any]) -> bool:
    """Whether a first person in ``span`` may be someone else's: it sits in a host paste, a fence, a blockquote or
    under a line shaped like a speaker's label.

    Shape cannot tell a speaker's name from a heading (``NameOne (PM):`` and ``Budget (Q3):``), so this decides only
    whose identity a first person takes, where a wrong owner is worse than a refusal. Who states any other fact is the
    judge's reading of the whole message.
    """
    start, end = _span_range(content, span)
    return (
        _span_in_host_paste(content, span)
        or (start >= 0 and in_transcript_speaker_block(content, start, end))
        or in_fenced_or_blockquoted_text(content, span.get("quote") or "", start=span.get("start"), end=span.get("end"))
    )


def evidence_span_context(content, span):
    """Read the complete sentence around the selected occurrence, preserving a preceding speaker label."""
    if "start" not in span:
        return evidence_context(content, span["quote"])
    start, end = span["start"], span["end"]
    left = max((m.end() for m in _CLAIM_SENTENCE_BREAK.finditer(content, 0, start)), default=0)
    left += len(content[left:start]) - len(content[left:start].lstrip(" \t"))
    quote_ends = span["quote"].endswith(tuple("。！？!?;；\n")) or (
        span["quote"].endswith(".") and (end >= len(content) or content[end].isspace())
    )
    right = (
        end if quote_ends else (after.end() if (after := _CLAIM_SENTENCE_BREAK.search(content, end)) else len(content))
    )
    return content[_include_colon_header(content, left, _CLAIM_SENTENCE_BREAK, strip_spaces=True) : right]


def evidence_span_neighbourhood(content, span):
    """Keep legacy source context or neighbours around the verified occurrence for entity binding."""
    if "start" not in span:
        return content
    before = list(_SIMPLE_SENTENCE_BREAK.finditer(content, 0, span["start"]))
    after = _SIMPLE_SENTENCE_BREAK.search(content, span["end"])
    return content[(before[-2].end() if len(before) >= 2 else 0) : (after.end() if after else len(content))]


def _cite(
    proposal: ClaimProposal,
    roots: tuple[RootEvidence, ...],
    *,
    subject_bound: bool,
    explicit_attribute_correction: bool,
) -> _Cited | None:
    """Pair every cited span with its complete root; None when no root qualifies."""
    paired = [
        (r, rs)
        for r in roots
        if r.capture_state == "complete"
        and not r.capture_gaps
        and (
            rs := [
                s for s in proposal["evidence_spans"] if (s["source_ref"], s["source_revision"]) == (r.ref, r.revision)
            ]
        )
    ]
    if not paired:
        return None
    records = [(r, s, evidence_span_context(r.content, s)) for r, rs in paired for s in rs]
    pasted = any(effective_origin(r) == "human_direct" and _span_in_host_paste(r.content, s) for r, s, _ in records)
    narrowed = tuple(replace(r, content="\n".join(ctx for rr, _, ctx in records if rr is r)) for r, _ in paired)
    by_origin = {o: tuple(r for r in narrowed if effective_origin(r) == o) for o in AUTHORITY_ORIGINS}
    return _Cited(
        proposal,
        narrowed,
        "\n".join(s["quote"] for _, s, _ in records),
        "\n".join(assertion_clause(ctx, s["quote"]) for _, s, ctx in records),
        tuple((s["quote"], evidence_span_neighbourhood(r.content, s)) for r, s, _ in records),
        "\n".join(r.content for r in narrowed),
        by_origin["human_direct"],
        by_origin["tool_observation"],
        by_origin["external_document"],
        subject_bound,
        explicit_attribute_correction,
        tuple(ctx for _, _, ctx in records),
        pasted,
    )


# Each rule returns the first refusal reason, or None.
def _not_asserted(c: _Cited) -> str | None:
    if c.proposal["statement_kind"] in UNASSERTED_STATEMENTS or (
        c.kind in (STATED_VALUE_KINDS | {"procedure", "intention"}) and _ROLE_ECHO.match(c.proposal["value_text"])
    ):
        return "statement_not_asserted"
    if c.pasted_block:
        return "other_speaker"
    if AUTHORITY_QUESTION.search(c.asserted or c.source_text):
        return "question_not_asserted"
    if (
        _HYPOTHETICAL.search(c.source_text)
        or UNASSERTED_UNCERTAINTY.search(c.source_text)
        or _UNDECIDED.search(c.source_text)
    ):
        return "hypothetical_or_undecided"
    if is_transient_request(c.source_text):
        return "transient_request_not_durable"
    if (
        c.kind in {"preference", "constraint", "decision"} and _QUOTED_OTHER.search(c.source_text)
    ) or attributed_to_another(c.source_text):
        return "other_speaker"
    return None


_EDGE_PUNCT = " \t\r\n。！？!?;；.，,、:：\"'“”‘’()（）[]【】"
_NOT_ONLY_RE = re.compile(r"\bnot\s+(?:only|just|merely)\b", re.I)


def _norm_clause_body(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).strip(_EDGE_PUNCT)


def _condition_supported(c: _Cited, condition: str, *, verdict: SupportVerdict | None) -> bool:
    """Require a literal condition beside the value, or inside every single-sentence cited span for a judged rewrite."""
    if condition_supports_value(c.source_text, condition, c.proposal["value_text"]):
        return True
    if verdict is None or verdict.state != "supported" or not c.sentences:
        return False
    norm_src = "\n".join(" ".join(unicodedata.normalize("NFC", ln).split()) for ln in c.source_text.splitlines())
    norm_val = " ".join(unicodedata.normalize("NFC", c.proposal["value_text"]).split())
    if norm_val and any(literal_spans(norm_src, norm_val)):
        return False
    return all(is_single_sentence(s) and condition_in_sentence(s, condition) for s in c.sentences)


def _verdict_condition_valid(cited: _Cited, condition: str, verdict: SupportVerdict) -> bool:
    """Verify a verdict condition is verbatim in-sentence and neither copies the sentence nor absorbs the value."""
    if (
        type(condition) is not str
        or not condition.strip()
        or not is_single_sentence(condition)
        or not _condition_supported(cited, condition, verdict=verdict)
        or not (nc := _norm_clause_body(condition))
    ):
        return False
    spans = (*cited.sentences, *(s["quote"] for s in cited.proposal["evidence_spans"]))
    if any(nc == _norm_clause_body(sp) for sp in spans):
        return False
    val = " ".join(unicodedata.normalize("NFC", cited.proposal["value_text"]).split())
    if cited.kind in VALUE_FREE_KINDS or not val:
        return True
    nv = _norm_clause_body(val)
    if nv and (
        nc == nv or (len(nv) >= 3 and nv in nc) or (val.isascii() and len(val) >= 2 and bound_literal(condition, val))
    ):
        return False
    ct = _condition_text(condition) or condition.strip()
    return all(
        not (vs := literal_spans(ns, val))
        or any(
            c.end() <= v.start()
            or c.start() >= v.end()
            or (v.end() - v.start()) - max(0, min(v.end(), c.end()) - max(v.start(), c.start())) >= 3
            for c in literal_spans(ns, ct)
            for v in vs
        )
        for s in cited.sentences
        if (ns := " ".join(unicodedata.normalize("NFC", s).split()))
    )


def _cond_key(text: str) -> str:
    stripped = _LEADING_DURABLE_ADVERB.sub("", text.strip())
    return _norm_clause_body(_condition_text(stripped or text)).casefold()


def _merge_specific_conditions(pool: list[str]) -> list[str]:
    """Keep the most specific grounded condition per overlapping chain; prefer cleaner surface text on key ties."""
    best_by_key: dict[str, str] = {}
    for item in pool:
        if not (key := _cond_key(item)):
            continue
        prev = best_by_key.get(key)
        if prev is None or len(item.strip()) <= len(prev.strip()):
            best_by_key[key] = item
    keys = list(best_by_key)
    return sorted(surface for k, surface in best_by_key.items() if not any(other != k and k in other for other in keys))


def _extends_into_value(cited: _Cited, original: str, extended: str) -> bool:
    """Whether ``extended`` prolongs the grounded trigger ``original`` right up to the value.

    With nothing left between trigger and value, the added words may be a further limit or the start of the
    conclusion, and the text alone cannot say which.
    """
    ok, ek = _cond_key(original), _cond_key(extended)
    if not ok or ok == ek or ok not in ek:
        return False
    text, val = (" ".join(unicodedata.normalize("NFC", t).split()) for t in (extended, cited.proposal["value_text"]))
    for sentence in cited.sentences:
        ns = " ".join(unicodedata.normalize("NFC", sentence).split())
        for cond in literal_spans(ns, text):
            for value in literal_spans(ns, val):
                if cond.end() <= value.start() and not ns[cond.end() : value.start()].strip() and not ek.endswith(ok):
                    return True
                if value.end() <= cond.start() and not ns[value.end() : cond.start()].strip() and not ek.startswith(ok):
                    return True
    return False


def _verdict_conditions_aligned(
    cited: _Cited,
    orig: list[str],
    grounded_valid: list[str],
    needs_repair: list[str],
    v_conds: tuple[str, ...],
    verdict: SupportVerdict,
) -> bool:
    """Require original conditions to be preserved, tightened, or typo-repaired without cross-clause replacement."""
    if not orig:
        return True
    cited_key = _cond_key(cited.source_text)
    g_keys = [_cond_key(g) for g in grounded_valid]
    v_keys = [_cond_key(vc) for vc in v_conds]

    def repairs(u_raw: str, v_key: str) -> bool:
        u_key = _cond_key(u_raw)
        if not u_key or _has_negation_marker(u_key) != _has_negation_marker(v_key):
            return False
        if _condition_supported(cited, u_raw, verdict=verdict) and len(v_key) >= 2 and v_key in u_key:
            return True
        if len(v_key) < 3:
            return False
        if SequenceMatcher(None, u_key, v_key).find_longest_match(0, len(u_key), 0, len(v_key)).size < 3:
            return False
        blocks = [b for b in SequenceMatcher(None, u_key, cited_key).get_matching_blocks() if b.size]
        return (
            bool(blocks)
            and blocks[0].a == 0
            and blocks[-1].a + blocks[-1].size == len(u_key)
            and sum(b.size for b in blocks) >= len(u_key) - max(1, len(u_key) // 6)
        )

    return all(any(repairs(u, vk) for vk in v_keys) for u in needs_repair) and all(
        any(gk and (vk in gk or gk in vk) for gk in g_keys) or any(repairs(u, vk) for u in needs_repair)
        for vk in v_keys
    )


def canonicalize_verdict_conditions(
    proposal: ClaimProposal, roots: tuple[RootEvidence, ...], verdict: SupportVerdict | None
) -> tuple[ClaimProposal, str | None]:
    """Canonicalize a structured verdict's conditions while preserving grounded qualifiers monotonically."""
    if not (
        is_nine_key_verdict(verdict)
        and verdict
        and verdict.state == "supported"
        and verdict.attribution == "author"
        and verdict.conditions is not None
    ):
        return proposal, None
    indep = tuple(r for r in roots if effective_origin(r) != "assistant_visible")
    rel = (
        tuple(r for r in indep if effective_origin(r) == "human_direct") if requires_human_evidence(proposal) else indep
    )
    if (cited := _cite(proposal, rel, subject_bound=True, explicit_attribute_correction=False)) is None:
        return proposal, None
    orig = list(proposal["conditions"])
    if verdict.conditions:
        grounded_valid = [c for c in orig if _verdict_condition_valid(cited, c, verdict)]
        needs_repair = [c for c in orig if c not in grounded_valid]
        if (
            verdict.scope != "conditional"
            or any(not _verdict_condition_valid(cited, vc, verdict) for vc in verdict.conditions)
            or not _verdict_conditions_aligned(cited, orig, grounded_valid, needs_repair, verdict.conditions, verdict)
            or any(_extends_into_value(cited, g, vc) for g in grounded_valid for vc in verdict.conditions)
        ):
            return proposal, "condition_not_supported"
        final = _merge_specific_conditions([*grounded_valid, *verdict.conditions])
    else:
        grounded = [c for c in orig if _condition_supported(cited, c, verdict=verdict)]
        if len(grounded) != len(orig):
            return proposal, "condition_not_supported"
        subj = proposal["subject"]
        subj_key = (
            _cond_key(subj)
            if verdict.scope == "durable"
            and not is_self_subject(subj)
            and not subj.startswith(("principal:", "unresolved-source:"))
            else ""
        )
        final = sorted(
            {
                g
                for g in grounded
                if not (verdict.scope == "durable" and _LEADING_DURABLE_ADVERB.fullmatch(g.strip()))
                and (not subj_key or ((gk := _cond_key(without_topic_particle(g))) and gk != subj_key))
            }
        )
    return (cast(ClaimProposal, dict(proposal, conditions=final)), None) if final != orig else (proposal, None)


def _scope_preserved(c: _Cited, *, verdict: SupportVerdict | None = None) -> str | None:
    conds, valid_to = c.proposal["conditions"], c.proposal["valid_to"]
    if any(not _condition_supported(c, cond, verdict=verdict) for cond in conds):
        return "condition_not_supported"
    if CONDITIONAL.search(c.source_text) and not conds:
        return "condition_not_preserved"
    if _LIMIT.search(c.source_text) and not conds and valid_to is None:
        return "missing_limitation"
    if valid_to is None and any(
        not any(bound_literal(cond, m.group()) for cond in conds) for m in RELATIVE_SCOPE.finditer(c.source_text)
    ):
        return "relative_scope_not_preserved"
    return None


def _authority(c: _Cited, *, semantic_support: bool = False) -> str | None:
    if not (c.human or c.observed or c.documents):
        return "no_independent_authority"
    if requires_human_evidence(c.proposal) and not c.human:
        return "requires_human_source"
    if any(not grounded_time(c.proposal.get(f), c.roots) for f in ("valid_from", "valid_to", "occurred_at")):
        return "time_not_grounded"
    return None


def _subject_binds(c: _Cited, *, normalized: bool = False) -> str | None:
    if c.subject_bound or c.kind == "alias":
        return None
    norm = fold_subject_text if normalized else (lambda text: text)
    subj, quoted = norm(c.subject), norm(c.quoted)
    spans = tuple((norm(q), norm(ctx)) for q, ctx in c.cited_spans)
    self_bound = is_self_subject(subj) and self_report_bound(c.source_text, c.proposal["value_text"], kind=c.kind)
    if (subj in quoted and not bound_literal(quoted, subj)) or (is_self_subject(subj) and not self_bound):
        return "subject_not_bound"
    return (
        None if (bound_literal(quoted, subj) or neighbourhood_binds(subj, spans) or self_bound) else "subject_not_bound"
    )


def _intention_proved(c: _Cited, *, verdict: SupportVerdict | None = None) -> str | None:
    if c.kind != "intention":
        return None
    if (intention := c.proposal.get("intention")) is None:
        return "intention_missing"
    if intention["target"] not in c.source_text and c.proposal["predicate"] not in c.source_text:
        return "intention_target_unproved"
    state = intention["state"]
    if state == "pending" and intention["cue"] not in c.source_text:
        return "intention_cue_unproved"
    refs = set(intention["state_evidence_refs"])
    auth = tuple(
        r
        for r in c.roots
        if f"{r.ref}@{r.revision}" in refs and effective_origin(r) in {"human_direct", "tool_observation"}
    )
    if state in {"completed", "cancelled"}:
        if is_nine_key_verdict(verdict) and verdict is not None:
            ok = (
                bool(auth)
                and (state == "cancelled" or verdict.polarity == "affirmative")
                and verdict.scope not in {"unasserted", "conditional"}
                and verdict.act != "unasserted"
            )
        else:
            txt = "\n".join(r.content for r in auth)
            ok = (
                (asserted_marker(_COMPLETION, txt) and not _NEGATED_COMPLETION.search(txt))
                if state == "completed"
                else asserted_marker(_CANCELLATION, txt)
            )
        if not ok:
            return "completion_unproved" if state == "completed" else "cancellation_unproved"
    return "expiry_unproved" if state == "expired" and c.proposal["valid_to"] is None else None


def _step_grounded(step: str, source_text: str, *, semantic_ok: bool) -> bool:
    """Require verbatim step match offline, or high-coverage stem/chunk grounding under a structured verdict."""
    if step and step in source_text:
        left = r"(?<![A-Za-z0-9])" if step[0].isascii() and step[0].isalnum() else ""
        right = r"(?![A-Za-z0-9])" if step[-1].isascii() and step[-1].isalnum() else ""
        if (not left and not right) or re.search(f"{left}{re.escape(step)}{right}", source_text) is not None:
            return True
    if (
        not semantic_ok
        or not (sf := nfkc_letters_and_digits(step).casefold())
        or any(re.search(rf"(?<!\d){d}(?!\d)", source_text) is None for d in re.findall(r"\d+", step))
    ):
        return False
    raw_ascii = re.findall(r"[a-z0-9]{3,}", step.casefold())
    if raw_ascii:
        src_low = source_text.casefold()
        if not all(re.search(rf"(?<![a-z0-9]){re.escape(w[:4])}", src_low) is not None for w in raw_ascii):
            return False
        if not re.sub(r"[a-z0-9]+", "", sf):
            return True
    tf = nfkc_letters_and_digits(source_text).casefold()
    covered = {k for i in range(len(sf) - 1) if sf[i : i + 2] in tf for k in (i, i + 1)}
    return (Counter(sf) & Counter(tf)).total() >= max(2, len(sf) * 4 // 5) and len(covered) >= max(2, len(sf) * 7 // 10)


def _step_negation_flipped(c: _Cited, step: str, exceptions: list[str]) -> bool:
    """Whether an affirmative procedure step drops an explicit prohibition in its cited source clause."""
    if _has_negation_marker(step):
        return False
    masks = [*c.proposal["conditions"], *exceptions]
    return any(_clause_has_negation(cl, step, masks) for s in c.sentences for cl in _value_clauses(s, step))


def _procedure_proved(c: _Cited, *, verdict: SupportVerdict | None = None) -> str | None:
    if c.kind != "procedure":
        return None
    if (proc := c.proposal.get("procedure")) is None:
        return "procedure_missing"
    basis = proc["verification_basis"]
    sem_ok = (
        basis in {"user_accepted", "unknown"}
        and verdict is not None
        and verdict.state == "supported"
        and verdict.attribution == "author"
        and verdict.act in {"procedure", "decision"}
        and verdict.scope in {"durable", "conditional"}
        and verdict.timing == "now"
        and bool(c.human)
        and not (c.observed or c.documents or c.pasted_block)
    )
    if any(not _step_grounded(step, c.source_text, semantic_ok=sem_ok) for step in proc["method"]):
        return "method_steps_unproved"
    if any(_step_negation_flipped(c, step, proc["non_applicable"]) for step in proc["method"]):
        return "negation_not_preserved"
    if any(cond not in c.source_text for cond in proc["non_applicable"]):
        return "method_exception_unproved"
    if sem_ok:
        return None
    return (
        "method_acceptance_unproved"
        if basis == "user_accepted"
        and (is_nine_key_verdict(verdict) or not any(asserted_marker(_ACCEPTANCE, r.content) for r in c.human))
        else "method_observation_unproved"
        if basis == "observed_once" and not c.observed
        else "method_is_suggestion"
        if basis in {"inferred_suggestion", "unknown"}
        else None
    )


def _statement_frame_entailed(c: _Cited) -> bool:
    """Whether one cited source sentence contains the complete ordered subject/relation/value frame."""
    if c.kind not in STATED_VALUE_KINDS:
        return False
    try:
        evidence = tuple(
            EvidenceReference(
                "direct_user" if effective_origin(r) == "human_direct" else "external_record",
                r.ref,
                evidence_context(r.content, sp["quote"]),
                c.subject if c.subject_bound and verified_human_ref(r) == c.subject else "",
            )
            for r in (*c.human, *c.observed, *c.documents)
            for sp in c.proposal["evidence_spans"]
            if (sp["source_ref"], sp["source_revision"]) == (r.ref, r.revision)
        )
        pred, val = c.proposal["predicate"], c.proposal["value_text"]
        return any(
            _fact_reference_supports(
                item,
                ClaimDraft.from_parts(subject=c.subject, predicate=label, value=val, scope_id="qualification-only"),
                label,
            )
            for label in dict.fromkeys((pred, *functional_predicate_labels(pred)))
            for item in evidence
        )
    except ValueError:
        return False


def _literal_evidence_supported(cited: _Cited) -> bool:
    """Whether the evidence itself states the complete claim frame, not only subject and value."""
    return (
        cited.kind not in STATED_VALUE_KINDS
        or cited.explicit_attribute_correction
        or (cited.kind == "fact" and cited.subject_bound and _negation(cited.proposal) is not None)
        or _statement_frame_entailed(cited)
    )


def literal_statement_supported(proposal: ClaimProposal, roots: tuple[RootEvidence, ...]) -> bool:
    """Whether the source directly states the complete literal assertion, not only its subject or value."""
    if proposal["kind"] not in STATED_VALUE_KINDS:
        return True
    bound, subject_bound, issue = bind_claim_subject(proposal, roots, semantic_support=False)
    return (
        issue is None
        and (cited := _cite(bound, roots, subject_bound=subject_bound, explicit_attribute_correction=False)) is not None
        and _literal_evidence_supported(cited)
    )


def literal_support(proposal: ClaimProposal, roots: tuple[RootEvidence, ...]) -> bool:
    """Single source for the judge-free literal path used by preparation and verification."""
    return qualify(proposal, roots, _legacy=True).state == "active" and literal_statement_supported(proposal, roots)


def _fact_entailed(c: _Cited) -> str | None:
    """Keep the claim-frame support check for durable facts except bound self-negations."""
    if c.kind != "fact" or c.explicit_attribute_correction or (c.subject_bound and _negation(c.proposal) is not None):
        return None
    return None if _statement_frame_entailed(c) else "fact_entailment_unproved"


def _fact_reference_supports(item: EvidenceReference, draft: ClaimDraft, label: str) -> bool:
    """Match exact version tokens and literal transitions through the existing relation checks."""
    supports = lambda ref_item, d: evidence_supports_claim(ref_item, d) or evidence_supports_relation(ref_item, d)  # noqa: E731
    val = draft.display_value
    if functional_predicate(label) == "当前版本" and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", val):
        quote, count = re.subn(
            rf"(?<![A-Za-z0-9_.-]){re.escape(val)}(?![A-Za-z0-9_-]|\.[A-Za-z0-9])", "v" + val, item.quote
        )
        if count:
            item, draft = (
                replace(item, quote=quote),
                ClaimDraft.from_parts(subject=draft.subject, predicate=label, value="v" + val, scope_id=draft.scope_id),
            )
    if supports(item, draft) or not FACT_REPLACEMENT.search(item.quote):
        return supports(item, draft)
    quote = re.sub(
        rf"({re.escape(label)})\s*(?:已经|已)?\s*(?:{FACT_REPLACEMENT.pattern})\s*",
        r"\1 is " if label.isascii() else r"\1 为 ",
        item.quote,
        flags=re.I,
    )
    return quote != item.quote and supports(replace(item, quote=quote), draft)


def _value_preserved(c: _Cited) -> str | None:
    val, conds = c.proposal["value_text"], c.proposal["conditions"]
    if c.kind not in VALUE_FREE_KINDS and val not in c.quoted:
        return "value_not_supported_by_quote"
    if c.kind in _POLARITY_KINDS and not preserves_qualifiers(c.source_text, val, conditions=conds, polarity_only=True):
        return "value_polarity_not_preserved"
    if (
        c.kind in {"preference", "decision"}
        and _NEGATION.search(c.source_text)
        and not _NEGATION.search(val)
        and not rejects_other_value(c.source_text, c.proposal)
    ):
        return "negation_not_preserved"
    return None


def rejects_other_value(content, proposal):
    """An explicit 'X, not Y' does not negate the positive X clause."""
    clauses = re.split(r"[，,;；。!?！？\n]", content)
    subj, pred, val = (proposal[k] for k in ("subject", "predicate", "value_text"))
    frame = re.compile(re.escape(subj) + r"\s*(?:应当|应该|应|仍然|仍)?" + re.escape(pred) + r"\s*" + re.escape(val))
    negatives = [c.strip() for c in clauses if _NEGATION.search(c)]
    return (
        bool(negatives)
        and any(frame.search(c) and not _NEGATION.search(c) for c in clauses)
        and all(
            (m := re.fullmatch(r"(?:不是|并非)([^\s，,。;；!?！？]{1,120})", cl)) is not None
            and val not in m.group(1)
            and not re.search(r"事实|确认|真的|真实|认真|意思|偏好|断言|承诺|决定|成立|正确", m.group(1))
            for cl in negatives
        )
    )


def _time_scope_known(c: _Cited) -> str | None:
    vf, vt, temporal = c.proposal["valid_from"], c.proposal["valid_to"], classify_durable_state_clause(c.source_text)
    if temporal == "past" and vf is None:
        return "historical_start_unknown"
    if temporal == "future" and vf is None and c.kind != "intention":
        return "future_start_unknown"
    return (
        "temporary_scope_unknown" if temporal == "temporary" and vt is None and not c.proposal["conditions"] else None
    )


_REFUSALS = (
    _not_asserted,
    _scope_preserved,
    _authority,
    _subject_binds,
    _intention_proved,
    _procedure_proved,
    _fact_entailed,
    _value_preserved,
    _time_scope_known,
)


def _value_clauses(sentence: str, value: str) -> tuple[str, ...]:
    clauses = tuple(c.strip() for c in CLAUSE_BREAK.split(sentence) if c.strip())
    if value:
        matched = tuple(c for c in clauses if bound_literal(c, value))
        if matched:
            return matched
    return clauses or ((sentence,) if sentence.strip() else ())


def _mask_tokens(text: str, tokens) -> str:
    masked = _NOT_ONLY_RE.sub(" ", text)
    for token in sorted((t for t in tokens if type(t) is str and t.strip()), key=len, reverse=True):
        masked = re.sub(re.escape(token.strip()), " ", masked, flags=re.I)
    return masked


def _explicit_negation(text: str) -> bool:
    return bool(_LATIN_NEGATION_RE.search(text) or _CJK_NEGATION_RE.search(text))


def _gapped_value_parts(clause: str, val: str) -> tuple[str, str] | None:
    """Split a self-negated value across one short non-negative gap when verbatim masking misses it."""
    cf, vf = clause.casefold(), val.casefold()
    for cut in range(2, len(val) - 1):
        if (p_pos := cf.find(vf[:cut])) >= 0 and (s_pos := cf.find(vf[cut:], p_end := p_pos + cut)) > p_end:
            if s_pos - p_end <= 6 and not _has_negation_marker(clause[p_end:s_pos]):
                return val[:cut], val[cut:]
    return None


def _clause_has_negation(clause: str, value: str, conditions=()) -> bool:
    if (
        value
        and value.casefold() not in clause.casefold()
        and _has_negation_marker(value)
        and (parts := _gapped_value_parts(clause, value)) is not None
    ):
        masked = _mask_tokens(clause, (*parts, *conditions))
    else:
        masked = _mask_tokens(clause, (value, *conditions))
    return _explicit_negation(masked)


def _has_negation_marker(text: str) -> bool:
    return bool(POLARITY.search(text) or _explicit_negation(text))


def _verdict_negation_preserved(cited: _Cited, verdict: SupportVerdict) -> str | None:
    """Refuse a claim whose own stance differs from its source's.

    The judge's reading of the source, set against what the stored fields deny on their own, decides this for every
    language. A settled intention carries its stance in ``state``, which ``_intention_proved`` checks. An
    affirmative reading of a clause that explicitly negates the value contradicts the text itself, so it is refused
    as well.
    """
    if not is_settled_intention(cited.proposal) and not polarity_preserved(verdict, *stored_wording(cited.proposal)):
        return "negation_not_preserved"
    if (
        cited.kind not in _POLARITY_KINDS
        or verdict.polarity != "affirmative"
        or _negation(cited.proposal) is not None
        or rejects_other_value(cited.source_text, cited.proposal)
    ):
        return None
    pred, val, conds = cited.proposal["predicate"], cited.proposal["value_text"], cited.proposal["conditions"]
    pred_neg = (pred,) if _explicit_negation(pred) else ()
    clauses = tuple(cl for s in cited.sentences for cl in _value_clauses(s, val))
    return (
        "negation_not_preserved" if any(_clause_has_negation(cl, val, (*pred_neg, *conds)) for cl in clauses) else None
    )


def _source_clause_opposed(cited: _Cited) -> bool:
    """Whether a value-bearing clause is negated or conditional, as opposed to another sentence."""
    value, conditions = cited.proposal["value_text"], cited.proposal["conditions"]
    return any(
        CONDITIONAL.search(sentence)
        or any(
            POLARITY.search(clause) or _clause_has_negation(clause, value, conditions)
            for clause in _value_clauses(sentence, value)
        )
        for sentence in cited.sentences
    )


def _structured_trait_reason(cited: _Cited, verdict: SupportVerdict) -> str | None:
    clause = cited.asserted or cited.source_text
    unasserted = "question_not_asserted" if ("?" in clause or "？" in clause) else "hypothetical_or_undecided"
    if verdict.scope == "unasserted" or verdict.act == "unasserted":
        return unasserted
    if verdict.scope == "ephemeral_turn" and cited.proposal["valid_to"] is None and not cited.proposal["conditions"]:
        return "relative_scope_not_preserved"
    if verdict.scope == "conditional" and not cited.proposal["conditions"]:
        return "qualified_statement"
    return "transient_request_not_durable" if verdict.act == "request" and cited.kind != "intention" else None


def _nine_key_timing_reason(cited: _Cited, verdict: SupportVerdict) -> str | None:
    start, end = canonical_time(cited.proposal["valid_from"]), canonical_time(cited.proposal["valid_to"])
    latest = max((t for r in cited.roots if (t := canonical_time(r.occurred_at)) is not None), default=None)
    if start is not None and end is not None and end <= start:
        return "temporal_scope_unknown"
    if verdict.timing == "past":
        if start is None or latest is None or start >= latest:
            return "historical_start_unknown"
        return "temporal_scope_unknown" if end is None or end > latest else None
    if (
        verdict.timing == "future"
        and cited.kind != "intention"
        and (start is None or latest is None or start <= latest)
    ):
        return "future_start_unknown"
    if (verdict.timing == "temporary" or verdict.scope == "ephemeral_turn") and end is None:
        return "temporary_scope_unknown"
    return "temporal_scope_unknown" if verdict.timing == "unknown" and cited.kind in STATED_VALUE_KINDS else None


def _reconcile_structured_verdict(cited: _Cited, verdict: SupportVerdict) -> str | None:
    """Enforce language-agnostic structural governance against a semantic verdict.

    Whether the person states the value or asks about it is the judge's reading (``scope`` and ``act``). A question
    mark cannot tell: "the printer is upstairs, can you note that?" states where the printer is.
    """
    nine_key = is_nine_key_verdict(verdict)
    unasserted = (UNASSERTED_STATEMENTS - {"unknown"}) if nine_key else UNASSERTED_STATEMENTS
    if cited.proposal["statement_kind"] in unasserted or (
        nine_key
        and cited.kind in (STATED_VALUE_KINDS | {"procedure", "intention"})
        and _ROLE_ECHO.match(cited.proposal["value_text"])
    ):
        return "statement_not_asserted"
    if cited.pasted_block or verdict.attribution != "author":
        return "other_speaker"
    if (trait_reason := _structured_trait_reason(cited, verdict)) is not None:
        return trait_reason
    common = (
        partial(_verdict_negation_preserved, verdict=verdict),
        partial(_authority, semantic_support=True),
        partial(_subject_binds, normalized=True),
    )
    rules = (
        (
            lambda c: (
                "condition_not_supported"
                if any(not _condition_supported(c, cond, verdict=verdict) for cond in c.proposal["conditions"])
                else None
            ),
            *common,
            partial(_intention_proved, verdict=verdict),
            partial(_procedure_proved, verdict=verdict),
            partial(_nine_key_timing_reason, verdict=verdict),
        )
        if nine_key
        else (
            _not_asserted,
            partial(_scope_preserved, verdict=verdict),
            *common,
            _intention_proved,
            _procedure_proved,
            _time_scope_known,
        )
    )
    return _first_rule_reason(cited, rules)


_STRUCTURAL_RULES = (
    _not_asserted,
    _scope_preserved,
    partial(_authority, semantic_support=True),
    partial(_subject_binds, normalized=True),
    _intention_proved,
    _procedure_proved,
    _time_scope_known,
)


def _first_rule_reason(cited: _Cited, rules) -> str | None:
    return next((reason for rule in rules if (reason := rule(cited)) is not None), None)


def _legacy_supported_reason(cited: _Cited) -> str | None:
    """4-key or historical support: keep the rules, except where semantics may substitute the value."""
    if _first_rule_reason(cited, _REFUSALS) is None:
        return None
    return "qualified_statement" if _source_clause_opposed(cited) else _first_rule_reason(cited, _STRUCTURAL_RULES)


def _qualification_reason(
    cited: _Cited, normalized: bool, support_state: str | None, verdict: SupportVerdict | None = None
):
    """Select semantic support gates without allowing a model to override source governance."""
    if not proposal_value_in_evidence(cited.proposal, tuple(r.content for r in cited.roots), require_full_value=False):
        return "value_not_supported_by_quote"
    if verdict is not None:
        if all(t is not None for t in (verdict.attribution, verdict.polarity, verdict.scope)):
            reason = (
                _reconcile_structured_verdict(cited, verdict)
                if verdict.state == "supported"
                else ("other_speaker" if verdict.attribution != "author" else f"evidence_support_{verdict.state}")
            )
        elif verdict.state == "supported":
            reason = _legacy_supported_reason(cited)
        elif verdict.state in {"unsupported", "uncertain"}:
            reason = f"evidence_support_{verdict.state}"
        elif verdict.state == "unavailable_input_budget":
            reason = "evidence_support_input_budget"
        elif (
            verdict.state == "unavailable" or str(verdict.state).startswith("unavailable_")
        ) and not verdict.judge_attempted:
            refusal = _first_rule_reason(cited, _REFUSALS)
            literal_ok = _literal_evidence_supported(cited) and cited.kind not in SEMANTIC_STATED_KINDS
            reason = refusal if refusal is not None else (None if literal_ok else EVIDENCE_INSUFFICIENT_REASON)
        else:
            reason = EVIDENCE_INSUFFICIENT_REASON
        if reason is not None or normalized:
            return reason
    return (
        _legacy_supported_reason(cited)
        if (normalized and support_state == "supported")
        else _first_rule_reason(cited, _REFUSALS)
    )


def qualify(
    proposal: ClaimProposal,
    roots: tuple[RootEvidence, ...],
    *,
    project_id: str | None = None,
    explicit_attribute_correction: bool = False,
    _subject_bound: bool = False,
    _support_state: str | None = None,
    _verdict: SupportVerdict | None = None,
    _legacy: bool = False,
) -> Qualification:
    """Source roles are necessary, never sufficient, to promote a proposal."""
    if proposal["kind"] == "observation":
        return Qualification("proposed", "derived_summary", "reflection_pending")
    normalized = positioned(proposal) and not _legacy
    verdict = support_verdict(proposal, roots) if (normalized and _verdict is None) else _verdict
    if normalized and _support_state is None:
        _support_state = verdict.state if verdict else "unavailable"
    condition_issue: str | None = None
    if normalized and verdict is not None:
        proposal, condition_issue = canonicalize_verdict_conditions(proposal, roots, verdict)
    if not _subject_bound:
        bound_proposal, subject_bound, binding_issue = bind_claim_subject(
            proposal, roots, semantic_support=normalized, verdict=verdict
        )
        if binding_issue is not None:
            return Qualification("proposed", "inferred_suggestion", binding_issue)
        if subject_bound:
            proposal, _subject_bound = bound_proposal, True
    if condition_issue is not None:
        return Qualification("proposed", "inferred_suggestion", condition_issue)
    return _qualify_citations(
        proposal, roots, normalized, _support_state, verdict, _subject_bound, explicit_attribute_correction
    )


def _qualify_citations(proposal, roots, normalized, support_state, verdict, subject_bound, explicit_correction):
    """Keep authority attached to the citations that independently establish the value."""
    spans = {(span["source_ref"], span["source_revision"]) for span in proposal["evidence_spans"]}
    independent = tuple(r for r in roots if effective_origin(r) != "assistant_visible")
    human_roots = tuple(r for r in independent if effective_origin(r) == "human_direct")
    eval_norm = normalized and not any(
        effective_origin(r) == "assistant_visible" and (r.ref, r.revision) in spans for r in roots
    )
    ok_reason = "normalized_evidence_supported" if normalized else "explicit_scoped_source"
    if human_roots or requires_human_evidence(proposal):
        human_cited = _cite(
            proposal, human_roots, subject_bound=subject_bound, explicit_attribute_correction=explicit_correction
        )
        if human_cited is None:
            if requires_human_evidence(proposal):
                any_ok = any(
                    (r.ref, r.revision) in spans and r.capture_state == "complete" and not r.capture_gaps for r in roots
                )
                return Qualification(
                    "proposed", "inferred_suggestion", "requires_human_source" if any_ok else "no_complete_root_span"
                )
        else:
            human_reason = _qualification_reason(
                human_cited, eval_norm and len(human_roots) == len(roots), support_state, verdict
            )
            if human_reason is None:
                return Qualification("active", "direct_report", ok_reason)
            if requires_human_evidence(proposal) or len(human_roots) == len(independent):
                return Qualification("proposed", "inferred_suggestion", human_reason)
    cited = _cite(proposal, independent, subject_bound=subject_bound, explicit_attribute_correction=explicit_correction)
    reason = (
        "no_complete_root_span"
        if cited is None
        else _qualification_reason(cited, eval_norm and not human_roots, support_state, verdict)
    )
    return (
        Qualification("proposed", "inferred_suggestion", reason)
        if reason is not None
        else Qualification("active", "observed", "observation_at_source_time")
    )


def valid_at(version: ClaimVersion, instant: str, *, historical: bool) -> bool:
    when, start, end = canonical_time(instant), canonical_time(version.valid_from), canonical_time(version.valid_to)
    return (
        not (historical and start is None)
        and (start is None or (when is not None and start <= when))
        and (end is None or (when is not None and when < end))
    )


def _chain_head(versions: tuple[ClaimVersion, ...]) -> ClaimVersion | None:
    return max(
        (v for v in versions if v.revision == 1 or v.replaces_revision is not None),
        key=lambda v: v.revision,
        default=None,
    )


def select_proposal(versions: tuple[ClaimVersion, ...], instant: str) -> ClaimVersion | None:
    """Return the unpromoted head of a claim when valid now so retrieval can expose it labelled."""
    head = _chain_head(versions)
    return head if head and head.state == "proposed" and valid_at(head, instant, historical=False) else None


def select_effective(
    versions: tuple[ClaimVersion, ...], instant: str, *, as_of: bool = False, known_at: str | None = None
) -> ClaimVersion | None:
    """Select a version with current authority, or the version effective at a requested instant."""
    if known_at is not None:
        if (known_time := canonical_time(known_at)) is None:
            return None
        versions = tuple(v for v in versions if (r := canonical_time(v.recorded_from)) is not None and r <= known_time)
    if (head := _chain_head(versions)) is None:
        return None
    auth_head = head.state != "proposed" and head.reason != VERIFIED_TURN_REASON
    superseded_dead = head.state == "superseded" and (
        (not as_of and known_at is None and head.reason == "health_superseded")
        or (head.reason == REPLACED_MEMBER_REASON and valid_at(head, instant, historical=as_of))
    )
    if superseded_dead or (as_of and head.valid_from is None and auth_head):
        return None
    if auth_head and valid_at(head, instant, historical=as_of):
        return None if head.state == "retracted" else head
    candidates = [
        v
        for v in versions
        if v.state in {"active", "superseded", "disputed", "retracted"}
        and v.reason != VERIFIED_TURN_REASON
        and valid_at(v, instant, historical=as_of or head.state == "disputed")
    ]
    chosen = max(candidates, key=lambda v: (canonical_time(v.valid_from) or "", v.revision), default=None)
    return None if chosen is None or chosen.state == "retracted" else chosen


def dated_after(new_start, old_start, new_times, old_times) -> bool:
    """Whether an assertion is known to follow another by stated start or source timestamps."""
    return bool(
        (new_start and old_start and new_start > old_start)
        or (new_times and old_times and min(new_times) > max(old_times))
    )


def states_a_value(version: ClaimVersion) -> bool:
    """Whether a claim version asserts a value (excluding value-free, unasserted, retracted, or unpromoted denials)."""
    p = version.payload
    return (
        p.get("kind") not in VALUE_FREE_KINDS
        and p.get("statement_kind") not in UNASSERTED_STATEMENTS
        and version.state != "retracted"
        and (version.state == "active" or not is_denial(p))
    )


def holds_instead(versions: tuple[ClaimVersion, ...], revision: int, instant: str) -> ClaimVersion | None:
    """Return the active effective version at ``instant`` when its normalized value differs from ``revision``."""
    stated, eff = next((v for v in versions if v.revision == revision), None), select_effective(versions, instant)
    if stated is None or eff is None or eff.state != "active" or eff.revision == revision:
        return None
    return (
        None
        if nfkc_letters_and_digits(eff.payload.get("value_text"))
        == nfkc_letters_and_digits(stated.payload.get("value_text"))
        else eff
    )
