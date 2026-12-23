"""Prepare source support and same-slot merge judgements outside publication transactions."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from difflib import SequenceMatcher
from functools import partial
from typing import Any

from ..contracts import ContractError, decode_payload
from . import private
from .candidate_lifecycle import model_subject
from .evidence_support import (
    SupportVerdict,
    is_nine_key_verdict,
    is_settled_intention,
    positioned,
    resume_support_fingerprint,
    stored_wording,
    support_fingerprint,
    validate_positions,
)
from .failure_policy import failure_category
from .support_batch import (
    SUPPORT_BATCH_LIMIT,
    split_batch_response,
    stance_messages,
    support_batch_messages,
    support_request_messages,
)

SUPPORT_MESSAGE_BUDGET = 64000
_RESUME_FULL_MESSAGE_BUDGET = 8000
_SUPPORT_PRECEDING_LIMIT = 400
_SUPPORT_SENTENCE_BREAK = re.compile(r"(?:[。！？!?;；\n]+|(?<=\.)(?=\s+))")
_SENTENCE_PUNCT = "。！？!?;；.\n \t\r"
_ADOPTION_RULE = (
    " Human explicitly adopted only the selected assistant slices. Judge the resulting decision, not assistant claims. "
    "Require all owner exclusions/prerequisites to remain. Adoption supports an intention only (completed/executed "
    "actions are unsupported). Attribution prefix is code metadata, not evidence."
)
_OBSERVATION_RULE = (
    " Inductive observation, not quotation/authorization. Judge complete body, subject and qualifications across "
    "cited sessions. Require a recurring pattern or synthesis supported by at least two sessions. Contradictions, "
    "stronger quantifiers and invented habits are unsupported. Action=new only."
)
_TRAIT_KEYS = ("attribution", "polarity", "scope", "act", "timing")
_RESUME_EXTRA_RULES = {
    "work_directive": (
        " Resume work-directive check (action=new only). Judge whether the author explicitly requests executing an "
        "actionable task right now in the cited sentence, in any language. Plain facts, provisional/tentative draft "
        "specs or status notes, undecided options, decisions, or preferences without an explicit imperative request "
        "to act are NOT work directives; only an explicit request to act now has act=request "
        "(support=supported, attribution=author, act=request, scope=ephemeral_turn|durable, timing=now|temporary). "
        "Unrelated sibling sentences do not invalidate an explicit directive. Open questions, conditionals, past "
        "narration, plain chat, third-party speech/quotes (attribution=third_party), or invalidating meta-commentary "
        "must return support=unsupported."
    ),
    "decision": (
        " Resume decision check (action=new only). Judge whether the author enacted or confirmed this decision/"
        "constraint (keeping negations verbatim) in the cited sentence, in any language. Unrelated sibling questions "
        "do not invalidate a settled decision; open questions, conditionals, third-party speech "
        "(attribution=third_party), dropped negations, or invalidating meta-commentary are unsupported."
    ),
    "verified_progress": (
        " Resume verified-progress check (action=new only). Judge whether the author affirmatively confirms this item "
        "is completed or verified (timing=now|past), in any language. Pending items, future plans, open questions, "
        "conditionals, third-party speech, or invalidating meta-commentary are unsupported."
    ),
}
_RESUME_PROPOSAL_SPECS = {
    "work_directive": ("work_directive", "user_work_directive", "request"),
    "decision": ("decision", "resume_decision", "decision"),
    "verified_progress": ("fact", "verified_progress", "assertion"),
}


def _bounded_window(parts) -> str:
    content = "\n".join(dict.fromkeys(parts))
    if len(content.encode("utf-8")) > 32000:
        raise ContractError("INPUT_INVALID", "support_input_budget")
    return content


def _call_support_judge(judge, messages, left) -> tuple[str, str | None]:
    try:
        private.require_outbound()
        remaining = left()
        return ("", "timeout") if remaining <= 0 else (judge(messages, remaining_seconds=remaining), None)
    except ContractError:
        raise
    except (RuntimeError, OSError) as exc:
        return "", _support_failure_code(exc)


def _verdict_from_result(fingerprint: str, result: dict[str, Any]) -> SupportVerdict:
    conds = tuple(result["conditions"]) if "conditions" in result else None
    args = (result["support"], result["target_ref"], result["target_revision"], result["action"])
    return SupportVerdict(
        fingerprint, *args, judge_attempted=True, conditions=conds, **{k: result.get(k) for k in _TRAIT_KEYS}
    )


def _prev_break_end(text: str, limit: int) -> int:
    return max((m.end() for m in _SUPPORT_SENTENCE_BREAK.finditer(text, 0, limit)), default=0)


def _sentence_window(
    text: str, at: int, stop: int, *, include_next: bool = False, keep_colon_header: bool = False
) -> tuple[int, int]:
    """Return the bounds of a sentence window with optional compact preceding and following context."""
    from .source_qualification import sentence_bounds

    if keep_colon_header:
        sent_left = _prev_break_end(text, at)
        if (prefix := text[:sent_left].rstrip()).endswith((":", "：")):
            sent_left = _prev_break_end(prefix, len(prefix))
        if text[at:stop].rstrip(" \t\r\"“”’'").endswith(tuple("。！？!?;；.\n")):
            sent_right = stop
        else:
            after = _SUPPORT_SENTENCE_BREAK.search(text, stop)
            sent_right = after.end() if after is not None else len(text)
    else:
        sent_left, sent_right = sentence_bounds(text, at, stop)
    prior_end = len(text[:sent_left].rstrip(_SENTENCE_PUNCT))
    prev_left = _prev_break_end(text, prior_end) if prior_end > 0 else sent_left
    left = prev_left if sent_left - prev_left <= _SUPPORT_PRECEDING_LIMIT else sent_left
    right = sent_right
    if include_next and (after_start := len(text) - len(text[sent_right:].lstrip(_SENTENCE_PUNCT))) < len(text):
        nxt = _SUPPORT_SENTENCE_BREAK.search(text, after_start)
        next_right = nxt.end() if nxt is not None else len(text)
        if next_right - sent_right <= _SUPPORT_PRECEDING_LIMIT:
            right = next_right
    return left, right


def _attributable_window(content: str, left: int, right: int) -> str:
    """``content[left:right]`` after the lines above it that may name another speaker, ``…`` marking what is left out.

    The judge decides whose words these are and cannot do so from the sentences alone.
    """
    from .source_qualification import lines_naming_speaker

    window = content[left:right]
    line = content[content.rfind("\n", 0, left) + 1 : left]
    if line.lstrip().startswith(">"):
        window = f"> {window}"
    heads = lines_naming_speaker(content, left)
    if not heads:
        return window
    adjoining = content[:left].rstrip().endswith(heads[-1])
    return "\n".join((*heads, *(() if adjoining else ("…",)), window))


def _span_support_context(content: str, span) -> str:
    """Return the cited sentence plus a short immediately preceding sentence without leaking trailing text."""
    from .claims import evidence_span_context

    if "start" in span and "end" in span:
        left, right = _sentence_window(content, span["start"], span["end"], keep_colon_header=True)
        return _attributable_window(content, left, right)
    return evidence_span_context(content, span)


def _resume_support_window(text: str, source) -> str:
    """Return full authored message for short messages, or bounded windows plus trailing framing for long ones."""
    from .episodes import _resume_text
    from .source_qualification import in_fenced_or_blockquoted_text

    authored = _resume_text(source)
    stripped, windows, start, has_hit = authored.strip(), [], 0, False
    while (at := authored.find(text, start)) >= 0:
        stop = at + len(text)
        if not in_fenced_or_blockquoted_text(authored, text, start=at, end=stop):
            has_hit = True
            if len(stripped.encode("utf-8")) <= _RESUME_FULL_MESSAGE_BUDGET:
                return stripped
            left, right = _sentence_window(authored, at, stop, include_next=True)
            if authored[left:right].strip():
                windows.append(_attributable_window(authored, left, right).strip())
        start = at + max(1, len(text))
    if has_hit:
        trimmed = authored.rstrip(" \t\r\n")
        body_end = len(trimmed.rstrip("。！？!?;；."))
        if body_end > 0 and (tail := trimmed[_prev_break_end(trimmed, body_end) :].strip()):
            if len(tail) <= _SUPPORT_PRECEDING_LIMIT and not any(tail in w for w in windows):
                windows.append(tail)
    return _bounded_window(windows)


def _iter_resume_targets(value, sources):
    """Yield deduplicated ``(slot_kind, text, source, fingerprint)`` entries for authored resume authorities."""
    from .episodes import _authored_sentences, _resume_text, source_origin

    by_ref, seen = {f"{s.ref}@{s.revision}": s for s in sources}, set()
    specs = (("goal", "work_directive"), ("decisions", "decision"), ("verified_progress", "verified_progress"))
    for proposal in value.get("resume_proposals") or ():
        items: list[tuple[str, str, Any]] = [
            (kind, item["text"], item.get("evidence_refs") or ())
            for field, kind in specs
            for item in ((proposal.get(field),) if field == "goal" else (proposal.get(field) or ()))
            if isinstance(item, dict) and type(item.get("text")) is str and item["text"]
        ]
        step = proposal.get("next_step")
        if type(step) is str and step and proposal.get("next_step_basis") in {"user_requested", "existing_plan"}:
            items.append(("work_directive", step, proposal.get("evidence_refs") or ()))
        for slot_kind, text, refs in items:
            for ref in refs:
                s = by_ref.get(ref)
                if s is None or source_origin(s) != "human_direct" or s.event.get("capture_state") != "complete":
                    continue
                authored = _resume_text(s)
                if text not in authored or not _authored_sentences(authored, text):
                    continue
                fp = resume_support_fingerprint(slot_kind, text, s.ref, s.revision, s.event["content"])
                if fp not in seen:
                    seen.add(fp)
                    yield slot_kind, text, s, fp


def resume_verdict_fingerprints(value, sources) -> frozenset[str]:
    """Return the exact resume support fingerprints expected for ``value`` on ``sources``."""
    return frozenset(fp for _, _, _, fp in _iter_resume_targets(value, sources))


@dataclass(frozen=True)
class _SupportEntry:
    slot: int
    eligible: Any
    fingerprint: str
    derived: bool
    extra_rule: str
    body: dict[str, Any] | None
    is_resume: bool = False


def _to_root(s):
    from .claims import RootEvidence

    e = s.event
    head = (s.ref, s.revision, e["origin"], e.get("source_original_origin"), e["content"], e["occurred_at"])
    tail = (
        e["capture_state"],
        s.session_id,
        bool(s.import_provenance_sha256),
        s.capture_gaps,
        e.get("source_principal"),
    )
    return RootEvidence(*head, *tail)


def _resume_body(slot_kind: str, text: str, source) -> dict[str, Any]:
    kind, pred, st_kind = _RESUME_PROPOSAL_SPECS[slot_kind]
    span = {"source_ref": source.ref, "source_revision": source.revision, "quote": text}
    src = {
        "source_ref": source.ref,
        "source_revision": source.revision,
        "content": _resume_support_window(text, source),
    }
    prop = {
        "kind": kind,
        "subject": "current_user",
        "predicate": pred,
        "value_text": text,
        "conditions": [],
        "statement_kind": st_kind,
        "evidence_spans": [span],
    }
    return {"proposal": prop, "sources": [src], "candidates": []}


def _collect_support_entries(value, sources, judge, candidates, *, adoption=False, observation=False):
    from .claims import literal_support

    contents = {(s.ref, s.revision): s.event["content"] for s in sources}
    roots, candidate_map = None, (candidates if isinstance(candidates, dict) else {})
    derived = adoption or observation
    base_rule = (_ADOPTION_RULE if adoption else "") + (_OBSERVATION_RULE if observation else "")
    verdicts: dict[int, SupportVerdict] = {}
    entries: list[_SupportEntry] = []
    total = 0

    def add_entry(slot: int, eligible, fp: str, is_derived: bool, rule: str, builder, *, is_resume: bool = False):
        try:
            body = builder()
        except ContractError as exc:
            if not is_derived and exc.code == "INPUT_INVALID" and exc.field == "support_input_budget":
                verdicts[slot] = SupportVerdict(fp, "unavailable_input_budget", judge_attempted=not is_resume)
                return
            raise
        entries.append(_SupportEntry(slot, eligible, fp, is_derived, rule, body, is_resume=is_resume))

    for proposal in value["claim_proposals"]:
        validate_positions(proposal, contents)
        if not positioned(proposal):
            continue
        slot, total = total, total + 1
        eligible = candidate_map.get(id(proposal), candidates if not candidate_map else ())
        fp = support_fingerprint(proposal, contents)
        if not derived and judge is None:
            roots = tuple(_to_root(s) for s in sources) if roots is None else roots
            if literal_support(proposal, roots):
                verdicts[slot] = SupportVerdict(fp, "supported")
                continue
        if judge is None:
            entries.append(_SupportEntry(slot, eligible, fp, derived, base_rule, None))
        else:
            builder = partial(_support_body, proposal, sources, eligible, adoption=adoption, observation=observation)
            add_entry(slot, eligible, fp, derived, base_rule, builder)
    if judge is not None and not derived:
        for slot_kind, text, source, fp in _iter_resume_targets(value, sources):
            slot, total = total, total + 1
            builder = partial(_resume_body, slot_kind, text, source)
            add_entry(slot, (), fp, False, _RESUME_EXTRA_RULES[slot_kind], builder, is_resume=True)
    return entries, verdicts, total


def _run_support_entries(collected, judge, batch_judge, *, batchable: bool, seconds: float, monotonic=time.monotonic):
    entries, verdicts, total = collected
    deadline = monotonic() + seconds

    def left():
        return deadline - monotonic()

    groups: dict[str, list[_SupportEntry]] = {}
    singles: list[_SupportEntry] = []
    for entry in entries:
        if batchable and entry.body is not None and not entry.eligible and not entry.is_resume:
            key = json.dumps([entry.body["sources"], entry.body["candidates"]], ensure_ascii=False, sort_keys=True)
            groups.setdefault(key, []).append(entry)
        else:
            singles.append(entry)
    failure_code = None
    for group in groups.values():
        tasks: dict[tuple[str, str], list[_SupportEntry]] = {}
        for e in group:
            tasks.setdefault((e.fingerprint, json.dumps(e.eligible, ensure_ascii=False, sort_keys=True)), []).append(e)
        failure_code = _run_batch(list(tasks.values()), verdicts, judge, batch_judge, left, failure_code)
    single_tasks: dict[tuple[str, str], list[_SupportEntry]] = {}
    for e in singles:
        single_tasks.setdefault((e.fingerprint, json.dumps(e.eligible, ensure_ascii=False, sort_keys=True)), []).append(
            e
        )
    for task in single_tasks.values():
        failure_code = _run_single_task(task, verdicts, judge, left, failure_code)
    if judge is not None:
        _read_denials_alone(entries, verdicts, judge, left, failure_code)
    return tuple(verdicts[slot] for slot in range(total))


def _read_denials_alone(entries, verdicts, judge, left, failure_code):
    """Read every assertion drawn from a denial once more without its source, in one request.

    A judge that has just read a prohibition also reads it into fields that lost it. An assertion that could not be
    read stays unavailable, like one the judge could not answer for, and is retried with it.
    """
    denied = [
        entry
        for entry in entries
        if (verdict := verdicts[entry.slot]).state == "supported"
        and verdict.polarity == "negative"
        and not is_settled_intention(entry.body["proposal"])
    ]
    if not denied:
        return
    worded = {entry.slot: stored_wording(entry.body["proposal"]) for entry in denied}
    ids = {fields: str(index) for index, fields in enumerate(dict.fromkeys(worded.values()))}
    items = [
        dict(id=key, subject=fields[0], predicate=fields[1], value_text=fields[2])
        | (dict(steps=fields[3:]) if fields[3:] else {})
        for fields, key in ids.items()
    ]
    raw = ""
    if failure_code is None:
        raw, failure_code = _call_support_judge(judge, stance_messages(items), left)
    try:
        read = split_batch_response(decode_payload(strip_json_fence(raw, error_name="stance_response")))
    except (ContractError, ValueError, TypeError):
        read = {}
    for entry in denied:
        answer = read.get(ids[worded[entry.slot]], {})
        if set(answer) == {"denial"} and isinstance(answer["denial"], str | None):
            verdicts[entry.slot] = replace(verdicts[entry.slot], claim_denial=answer["denial"])
            continue
        state = "unavailable" if failure_code is None else "unavailable_" + failure_category(failure_code)
        verdicts[entry.slot] = SupportVerdict(entry.fingerprint, state, failure_code=failure_code, judge_attempted=True)


def prepare_support(
    value,
    sources,
    judge,
    *,
    candidates=(),
    remaining_seconds=1.0,
    adoption=False,
    observation=False,
    batch_judge=None,
) -> tuple[SupportVerdict, ...]:
    """Use literal fallback only when no judge is configured; otherwise route every positioned proposal to the judge."""
    collected = _collect_support_entries(value, sources, judge, candidates, adoption=adoption, observation=observation)
    batchable = not (adoption or observation) and judge is not None and batch_judge is not None
    return _run_support_entries(collected, judge, batch_judge, batchable=batchable, seconds=remaining_seconds)


def _run_single_task(task: list[_SupportEntry], verdicts, judge, left, failure_code):
    entry = task[0]

    def unavail(state="unavailable", code=None, att=True):
        return SupportVerdict(entry.fingerprint, state, failure_code=code, judge_attempted=att)

    if judge is None:
        verdict = unavail(att=False)
    elif failure_code is not None:
        verdict = unavail("unavailable_" + failure_category(failure_code), code=failure_code)
    elif left() <= 0:
        failure_code = "timeout"
        verdict = unavail("unavailable_transient", code="timeout")
    else:
        assert entry.body is not None
        verdict = None
        try:
            messages = support_request_messages(
                entry.body, extra_rule=entry.extra_rule, budget=SUPPORT_MESSAGE_BUDGET, derived=entry.derived
            )
        except ContractError as exc:
            if not entry.derived and exc.code == "INPUT_INVALID" and exc.field == "support_input_budget":
                verdict = unavail("unavailable_input_budget", att=not entry.is_resume)
            else:
                raise
        if verdict is None:
            raw, failure_code = _call_support_judge(judge, messages, left)
            if failure_code is not None:
                verdict = unavail("unavailable_" + failure_category(failure_code), code=failure_code)
            else:
                try:
                    verdict = _verdict_from_result(entry.fingerprint, judgement_result(raw, entry.eligible))
                except (ContractError, ValueError, TypeError):
                    if entry.derived:
                        raise
                    verdict = unavail()
                if entry.is_resume and not is_nine_key_verdict(verdict):
                    verdict = unavail()
    for item in task:
        verdicts[item.slot] = verdict
    return failure_code


def _decode_batch_verdict(entry: _SupportEntry, result) -> SupportVerdict:
    if result is not None:
        try:
            return _verdict_from_result(entry.fingerprint, validate_judgement(dict(result), list(entry.eligible)))
        except (ContractError, ValueError, TypeError):
            pass
    return SupportVerdict(entry.fingerprint, "unavailable", judge_attempted=True)


def _assign_batch_verdicts(tasks, resolved, verdicts, judge, left, failure_code):
    """Apply decoded batch verdicts and retry individually only when the whole batch envelope failed to parse."""
    for index, task in enumerate(tasks):
        verdict = _decode_batch_verdict(task[0], resolved.get(str(index)))
        if not resolved and verdict.state == "unavailable" and failure_code is None and left() > 0:
            failure_code = _run_single_task(task, verdicts, judge, left, failure_code)
            continue
        for item in task:
            verdicts[item.slot] = verdict
    return failure_code


def _run_batch(tasks, verdicts, judge, batch_judge, left, failure_code):
    def set_all(state: str, code):
        for task in tasks:
            verdict = SupportVerdict(task[0].fingerprint, state, failure_code=code, judge_attempted=True)
            for entry in task:
                verdicts[entry.slot] = verdict
        return code

    def split_run(cut: int):
        code = _run_batch(tasks[:cut], verdicts, judge, batch_judge, left, failure_code)
        return _run_batch(tasks[cut:], verdicts, judge, batch_judge, left, code)

    if failure_code is not None:
        return set_all("unavailable_" + failure_category(failure_code), failure_code)
    if left() <= 0:
        return set_all("unavailable_transient", "timeout")
    if len(tasks) > SUPPORT_BATCH_LIMIT:
        return split_run(SUPPORT_BATCH_LIMIT)
    if len(tasks) == 1:
        return _run_single_task(tasks[0], verdicts, judge, left, failure_code)
    source_body = tasks[0][0].body
    assert source_body is not None
    items = [{"id": str(i), "proposal": t[0].body["proposal"]} for i, t in enumerate(tasks) if t[0].body is not None]
    try:
        messages = support_batch_messages(source_body, items, budget=SUPPORT_MESSAGE_BUDGET)
    except ContractError as exc:
        if exc.code == "INPUT_INVALID" and exc.field == "support_input_budget":
            return split_run(len(tasks) // 2)
        raise
    raw, failure_code = _call_support_judge(batch_judge, messages, left)
    if failure_code is not None:
        return set_all("unavailable_" + failure_category(failure_code), failure_code)
    try:
        resolved = split_batch_response(decode_payload(strip_json_fence(raw, error_name="support_batch_response")))
    except (ContractError, ValueError, TypeError):
        resolved = {}
    return _assign_batch_verdicts(tasks, resolved, verdicts, judge, left, failure_code)


def strip_json_fence(raw: str, *, error_name: str = "judgement_result") -> str:
    """Unwrap optional Markdown code fences around a single JSON object response."""
    if type(raw) is not str:
        raise ValueError(f"{error_name}_not_text")
    encoded = raw.strip()
    if not encoded.startswith("```"):
        return encoded
    lines = encoded.splitlines()
    if len(lines) < 3 or lines[0].strip() not in {"```", "```json"} or lines[-1].strip() != "```":
        raise ValueError(f"{error_name}_fence")
    return "\n".join(lines[1:-1]).strip()


def judgement_result(raw, candidates):
    """Validate the shared support/action decision against only the supplied versions."""
    return validate_judgement(decode_payload(strip_json_fence(raw)), candidates)


_REQUIRED_VERDICT_KEYS = frozenset({"support", "action", "target_ref", "target_revision"})
_VERDICT_ENUMS = {
    "support": ("supported", "unsupported", "uncertain"),
    "action": ("new", "update", "duplicate"),
    "attribution": ("author", "third_party", "quoted_or_example"),
    "polarity": ("affirmative", "negative"),
    "scope": ("durable", "conditional", "ephemeral_turn", "unasserted"),
    "act": ("assertion", "decision", "preference", "constraint", "procedure", "request", "unasserted"),
    "timing": ("now", "future", "past", "temporary", "unknown"),
}
_SEVEN_KEYS = _REQUIRED_VERDICT_KEYS | frozenset(("attribution", "polarity", "scope"))
_NINE_KEYS = _SEVEN_KEYS | frozenset(("act", "timing"))
_VALID_KEY_SETS = (_REQUIRED_VERDICT_KEYS, _SEVEN_KEYS, _NINE_KEYS, _NINE_KEYS | frozenset(("conditions",)))


_SHA256_CLAIM_TYPO_RE = re.compile(r"^claim-[0-9a-f]{56,72}$")
_SHA256_CLAIM_EXACT_RE = re.compile(r"^claim-[0-9a-f]{64}$")


def _resolve_candidate_ref(ref: Any, rev: Any, candidates) -> tuple[str, int] | None:
    """Resolve a unique exact or near-exact 64-hex SHA-256 candidate ref and revision."""
    if type(ref) is not str:
        return None
    if (rev is None or (type(rev) is int and rev == 0)) and len(
        exact := [c for c in candidates if c["ref"] == ref]
    ) == 1:
        return ref, exact[0]["revision"]
    if type(rev) is not int:
        return None
    if any((c["ref"], c["revision"]) == (ref, rev) for c in candidates):
        return ref, rev
    if not _SHA256_CLAIM_TYPO_RE.match(ref):
        return None
    scored = [
        (SequenceMatcher(None, ref, c["ref"]).ratio(), c["ref"])
        for c in candidates
        if c["revision"] == rev and type(c["ref"]) is str and _SHA256_CLAIM_EXACT_RE.match(c["ref"])
    ]
    high = [cand_ref for ratio, cand_ref in scored if ratio >= 0.80]
    if len(high) == 1 and sum(1 for ratio, _ in scored if ratio >= 0.60) == 1:
        return high[0], rev
    return None


def validate_judgement(result: dict[str, Any], candidates):
    """Check a decoded verdict's symbols, optional semantic traits, conditions, and exact candidate version."""
    if not isinstance(result, dict) or set(result) not in _VALID_KEY_SETS:
        raise ContractError("DERIVATION_INVALID", "support_verdict")
    for key, allowed in _VERDICT_ENUMS.items():
        if key in result and result[key] not in allowed:
            raise ContractError("DERIVATION_INVALID", "support_verdict" if key in {"support", "action"} else key)
    if result["action"] == "new" and result["target_ref"] == "":
        result = dict(result, target_ref=None)
    if "conditions" in result:
        raw_conds = result["conditions"]
        if type(raw_conds) is not list or any(type(c) is not str or not c.strip() for c in raw_conds):
            raise ContractError("DERIVATION_INVALID", "conditions")
        cleaned = [] if result["support"] != "supported" else list(dict.fromkeys(c.strip() for c in raw_conds))
        if result["support"] == "supported" and (
            (result["scope"] != "conditional" and cleaned) or (result["scope"] == "conditional" and not cleaned)
        ):
            raise ContractError("DERIVATION_INVALID", "conditions")
        result = dict(result, conditions=cleaned) if cleaned != raw_conds else result
    ref, rev = result["target_ref"], result["target_revision"]
    if result["action"] == "new":
        if ref is not None or rev is not None:
            raise ContractError("DERIVATION_INVALID", "merge_target")
    else:
        resolved = _resolve_candidate_ref(ref, rev, candidates)
        if resolved is None:
            raise ContractError("DERIVATION_INVALID", "merge_target")
        if resolved != (ref, rev):
            result = dict(result, target_ref=resolved[0], target_revision=resolved[1])
    return result


def _head_version(tx, ref: str):
    return next((v for v in tx.claims.versions(ref) if v.revision == v.current_revision), None)


_NOMINATE = object()


def merge_candidates(tx, proposal, scope_id, *, now, entity=None, vector_hits=(), paging=None, verdict=None) -> Any:
    """Find claims in this audience whose slot reads as this proposal's, under its own subject or a verified alias."""
    from .aliases import entity_alias_proof
    from .claims import bind_claim_subject, evidence_refs, slot_reading, valid_at

    if entity is not None:
        from .entity_candidates import entity_candidates

        return entity_candidates(tx, entity, now=now, vector_hits=vector_hits)
    page = paging is not None
    after, limit = paging if page else (None, 16)
    nominate = verdict is _NOMINATE
    bound, _, issue = bind_claim_subject(
        proposal,
        tx.claims.roots(evidence_refs(proposal)),
        semantic_support=True,
        verdict=None if nominate else verdict,
        nominate_only=nominate,
    )
    if issue:
        return ((), None) if page else ()

    def alias_live(alias) -> bool:
        sql = "SELECT 1 FROM entity_alias_proofs WHERE alias_ref=? AND alias_revision=?"
        if tx._check().execute(sql, (alias.ref, alias.revision)).fetchone() is None:
            return True
        target = _head_version(tx, alias.payload["alias"]["target_ref"])
        return target is not None and entity_alias_proof(tx, alias, target, now)

    subjects = {bound["subject"]} | {
        alias.payload["subject"]
        for ref in tx.claims.merge_lookup(scope_id, alias_name=proposal["subject"], instant=now)
        if (alias := _head_version(tx, ref)) is not None
        and alias.state == "active"
        and alias.scope_id == scope_id
        and valid_at(alias, now, historical=False)
        and alias_live(alias)
    }
    readings = {slot_reading(dict(bound, subject=s)) for s in subjects}
    refs = tx.claims.merge_lookup(
        scope_id,
        subjects=subjects,
        predicate=bound["predicate"],
        kind=proposal["kind"],
        conditions=proposal["conditions"],
        options=dict(after=after, limit=limit, by_id=page),
    )
    found = tuple(
        dict(ref=h.ref, revision=h.revision, payload=h.payload)
        for ref in refs
        if (h := _head_version(tx, ref)) is not None
        and h.scope_id == scope_id
        and h.state in {"active", "proposed", "disputed"}
        and slot_reading(h.payload) in readings
    )[:limit]
    return (found, refs[-1] if len(refs) == limit else None) if page else found


def prepare_publication(
    storage, context, value, sources, judge, *, remaining_seconds=1.0, clock=None, batch_judge=None
):
    """Read candidate slots before judgement, without retaining a transaction across the request."""
    if not any(positioned(p) for p in value["claim_proposals"]) and not (
        judge is not None and value.get("resume_proposals")
    ):
        return ()
    candidates, now = {}, (clock.utc_now() if clock is not None else datetime.now(UTC).isoformat())
    with storage.read(context, remaining_seconds=remaining_seconds) as tx:
        full_sources = tuple(tx.source(s.ref, s.revision) for s in sources)
        if any(s is None for s in full_sources):
            raise ContractError("SOURCE_MISSING")
        scope_by_ref = {s.ref: s.scope_id for s in sources}
        for p in value["claim_proposals"]:
            if positioned(p) and (scope_id := scope_by_ref.get(p["evidence_spans"][0]["source_ref"])) is not None:
                candidates[id(p)] = merge_candidates(tx, p, scope_id, now=now, verdict=_NOMINATE)
    targets = tuple((item["ref"], item["revision"]) for entries in candidates.values() for item in entries)
    monotonic = clock.monotonic if clock is not None else time.monotonic
    with private.using_outbound_check(lambda: _publication_blocked(storage, context, full_sources, targets, clock)):
        collected = _collect_support_entries(value, full_sources, judge, candidates)
        batchable = judge is not None and batch_judge is not None
        return _run_support_entries(
            collected, judge, batch_judge, batchable=batchable, seconds=remaining_seconds, monotonic=monotonic
        )


def _without_conditions(proposal):
    """Leave the extracted conditions out, so the judge reads the trigger from the source instead of repeating them."""
    shown = {key: value for key, value in proposal.items() if key != "conditions"}
    if shown.get("procedure"):
        shown["procedure"] = {key: value for key, value in shown["procedure"].items() if key != "conditions"}
    return shown


def _support_body(proposal, sources, candidates=(), *, adoption=False, observation=False, conditions=False):
    """The source-bound projection of one support judgment; untrusted content stays data."""
    ids: dict[str, str] = {}
    proj = partial(model_subject, sources=sources, identities=ids)
    src_entries = []
    for s in sources:
        spans = [
            sp for sp in proposal["evidence_spans"] if (sp["source_ref"], sp["source_revision"]) == (s.ref, s.revision)
        ]
        content = (
            "\n".join(sp["quote"] for sp in spans)
            if adoption
            else _bounded_window(_span_support_context(s.event["content"], sp) for sp in spans)
        )
        src_entries.append(dict(source_ref=s.ref, source_revision=s.revision, content=content))
    shown = proposal if adoption or observation or conditions else _without_conditions(proposal)
    return {
        "proposal": dict(shown, subject=proj(proposal["subject"])),
        "sources": src_entries,
        "candidates": [
            dict(it, payload=dict(it["payload"], subject=proj(it["payload"]["subject"]))) for it in candidates
        ],
    }


def support_messages(
    proposal, sources, candidates=(), *, adoption=False, observation=False, conditions=False, memory_instruction=None
):
    """Format a judgement using already authorized source windows and merge candidates.

    ``conditions`` shows the proposal's own conditions, for a comparison that does not ask the judge to read them.
    """
    rule = (_ADOPTION_RULE if adoption else "") + (_OBSERVATION_RULE if observation else "")
    body = _support_body(
        proposal, sources, candidates, adoption=adoption, observation=observation, conditions=conditions
    )
    return support_request_messages(
        body,
        extra_rule=rule,
        budget=SUPPORT_MESSAGE_BUDGET,
        memory_instruction=memory_instruction,
        derived=adoption or observation,
    )


def _support_failure_code(exc):
    """Keep bounded machine error codes, never exception text or provider response bodies."""
    code, detail = getattr(exc, "error_type", "model_unavailable"), getattr(exc, "detail", None)
    if code == "http_status" and isinstance(detail, str) and len(detail) == 3 and detail.isdigit():
        return "http_" + detail
    return (
        code if isinstance(code, str) and len(code) <= 80 and code.replace("_", "").isalnum() else "model_unavailable"
    )


def _publication_blocked(storage, context, sources, targets, clock):
    """Recheck source authority, selected target versions and private policy before every judgement request."""
    versions = []
    with storage.read(context, remaining_seconds=1.0) as tx:
        for source in sources:
            tx.claims.require_live_source(source.ref, source.revision)
            if (current := tx.source(source.ref, source.revision)) is None or current.suppressed:
                raise ContractError("ACCESS_DENIED", "authority_revoked")
        for ref, revision in targets:
            if (version := tx.claims.version(ref, revision)) is None or version.suppressed:
                raise ContractError("ACCESS_DENIED", "authority_revoked")
            if version.current_revision != revision:
                raise ContractError("VERSION_CONFLICT", "memory_epoch")
            tx.claims.require_target(version)
            versions.append(version)
    return clock is not None and private.outbound_blocked(storage, clock, context, sources=sources, claims=versions)
