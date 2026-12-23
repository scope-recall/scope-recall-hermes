"""Bounded, source-grounded episode and resume rules. No database or model I/O."""

from __future__ import annotations

import hashlib
import json
import re

from ..contracts import ContractError
from .claims import canonical_time
from .evidence_support import (
    is_nine_key_verdict,
    polarity_preserved,
    requires_semantic_judge,
    resume_support_verdict,
)
from .source_qualification import (
    AUTHORITY_QUESTION,
    CONDITIONAL,
    REPORTED_SPEECH,
    in_fenced_or_blockquoted_text,
    outside_host_paste,
    preserves_qualifiers,
    sentence_bounds,
)
from .source_records import source_origin as source_origin

TOPIC_BREAK = re.compile(r"换个话题|另一个话题|转去|转到|接下来讨论|switch (?:topic|to)|new topic", re.I)
#: A condition or supposition (``CONDITIONAL``), uncertainty or someone else's words: a source that says what would
#: hold or what was said, so "要是周五前做完，整个任务完成" or "If a tool failed because of setup state, capture the
#: FIX" reports no finished or failed episode.
UNSETTLED = re.compile(CONDITIONAL.pattern + r"|也许|可能|引用|据说|他说|她说|hypothetical|perhaps|maybe|quoted", re.I)
UNFINISHED = re.compile(
    r"尚未|还没|未完成|没有完成|没通过|未通过|not (?:yet |been )?(?:done|complete|passed)|will |going to|计划|打算",
    re.I,
)
#: Loose, and deliberately so: this gates a *quoted* ``verified_progress`` line
#: that the model already had to lift verbatim from an authorized source.  It
#: is not a terminal-state rule and must not be used as one.
FINISHED = re.compile(
    r'完成|通过|已确认|已经确认|确认了|done|completed|passed|verified|confirmed|exit.code["\s:：=]*0\b', re.I
)
WORK_REQUEST = re.compile(
    r"请|帮我|麻烦|我要|我想(?:做|把|写|完成|制作)|下一步|先做|继续(?:做|处理|实现|检查)|(?:目标|任务)(?:是|为)|please|help me|next step|(?:work|working) on|let[’\']s",
    re.I,
)

#: The three terminal markers, each required to name *what* reached that state,
#: ``failed`` included.  In one store, ending the episode on a bare
#: ``失败``/``failed`` anywhere in a source produced 32 failed episode versions
#: and not one of them was a real failure: the only live source that still
#: reaches this rule says "two prior failed questions remain in evidence",
#: an adjective, 4 KB into a 7,674-character tool transcript.  A wrongly failed
#: episode is not merely mislabelled, it drops out of resume injection
#: (``core/background_context.py`` admits only ``open`` and ``interrupted``),
#: so live work disappears silently.  The machine signal is kept as its own
#: arm: a non-zero exit code is an observed outcome, not prose about one.
EPISODE_CANCELLED = re.compile(
    r"(?:取消|cancel(?:led)?)(?:整个)?(?:此|这个|该|the |this )?(?:任务|task)|任务(?:已)?取消", re.I
)
EPISODE_FAILED = re.compile(
    r'(?:整个任务|全部工作|任务|全部)(?:已经|已|都)?失败|(?:whole task|all work|the task) (?:is |was |has )?failed|exit.code["\s:：=]*[1-9]\d*',
    re.I,
)
EPISODE_COMPLETED = re.compile(
    r"(?:整个任务|全部工作|任务|全部)(?:已经|已|全部|都)?(?:完成|做完|搞定)|(?:whole task|all work|the task) (?:is |was |has been )?(?:completed|done|finished)",
    re.I,
)


def _resume_text(source) -> str:
    """Only the author's framing can attest work; a host-pasted document is source material."""
    content = source.event["content"]
    return outside_host_paste(content) if source_origin(source) == "human_direct" else content


def _authored_sentences(authored: str, text: str | None) -> tuple[str, ...]:
    """Return deduplicated complete sentences containing ``text`` outside fenced or blockquoted blocks."""
    if text is None or not text:
        return (authored,)
    sentences: list[str] = []
    start = 0
    while True:
        at = authored.find(text, start)
        if at < 0:
            break
        stop = at + len(text)
        if not in_fenced_or_blockquoted_text(authored, text, start=at, end=stop):
            left, right = sentence_bounds(authored, at, stop)
            segment = authored[left:right]
            if segment:
                sentences.append(segment)
        start = at + max(1, len(text))
    return tuple(dict.fromkeys(sentences))


_RESUME_SCOPES = frozenset({"durable", "ephemeral_turn"})
_RESUME_VERDICT_RULES = {
    "work_directive": (
        None,
        frozenset({"request", "decision", "constraint", "procedure"}),
        frozenset({"now", "temporary"}),
    ),
    "decision": (
        None,
        frozenset({"decision", "constraint", "preference", "procedure", "assertion"}),
        frozenset({"now", "temporary", "future"}),
    ),
    "verified_progress": ("affirmative", frozenset({"assertion", "decision", "procedure"}), frozenset({"now", "past"})),
}
_RESUME_AUTHORITY = {
    "goal": ("work_directive", "goal_authority"),
    "decisions": ("decision", "resume_authority"),
    "verified_progress": ("verified_progress", "resume_authority"),
}


def _supported_goal_source(source, text: str, evidence_refs) -> bool:
    if f"{source.ref}@{source.revision}" not in evidence_refs:
        return False
    if source_origin(source) != "human_direct" or source.capture_gaps:
        return False
    authored = _resume_text(source)
    if text not in authored or not _asks_for_work(source, text):
        return False
    verdict = resume_support_verdict("work_directive", text, source)
    if verdict is not None and is_nine_key_verdict(verdict):
        return True
    return any(WORK_REQUEST.search(sentence) for sentence in _authored_sentences(authored, text))


def supported_work_goal(proposal, sources):
    goal = proposal["goal"]
    text = goal["text"]
    refs = goal["evidence_refs"]
    return any(_supported_goal_source(source, text, refs) for source in sources)


def source_watermark(refs) -> str:
    return (
        "watermark-"
        + hashlib.sha256(json.dumps(list(refs), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    )


def _said_state(raw: str) -> str | None:
    """The state a message's words give the task, plainly and with their qualifiers: cancelled, failed, completed
    with nothing left unfinished, or open again (paused, resumed); None when they give none."""
    cancelled = EPISODE_CANCELLED.search(raw)
    failed = EPISODE_FAILED.search(raw)
    completed = EPISODE_COMPLETED.search(raw)
    if cancelled and preserves_qualifiers(raw, cancelled.group()):
        return "cancelled"
    if failed and preserves_qualifiers(raw, failed.group()):
        return "failed"
    if completed and preserves_qualifiers(raw, completed.group()) and not UNFINISHED.search(raw):
        return "completed"
    if any(
        preserves_qualifiers(raw, marker.group())
        for marker in re.finditer(r"暂停|先停|继续|\b(?:pause|resume|continue)\b", raw, re.I)
    ):
        return "open"
    return None


def state_from_sources(sources, *, has_goal=False, previous="unknown") -> str:
    state = previous
    # Occurrence order is independent of import/arrival order. Unknown times
    # cannot be used to establish a newer terminal state over an existing one.
    ordered = sorted(sources, key=lambda s: (canonical_time(s.event["occurred_at"]) or "", s.ref, s.revision))
    for source in ordered:
        if source.event["occurred_at"] is None and state != "unknown":
            continue
        if source_origin(source) not in {"human_direct", "tool_observation", "host_generated"} or source.capture_gaps:
            continue
        # A tool call that failed, was stopped or came back cut off (stored ``partial``) tells its own outcome, not the
        # task's: a grep that finds nothing exits 1, a command the person stopped exits 130.  Read as the task's, such
        # a result would turn the open task failed, and resume offers only an open or an interrupted one.
        if source_origin(source) == "tool_observation" and source.event.get("capture_state") != "complete":
            continue
        raw = _resume_text(source)
        if UNSETTLED.search(raw):
            continue
        if source_origin(source) == "host_generated":
            # Only exact structured host lifecycle observation can end a turn;
            # a model's narration of interruption is not that observation.
            try:
                lifecycle = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if type(lifecycle) is dict and lifecycle.get("lifecycle") == "interrupted":
                state = "interrupted"
            continue
        if AUTHORITY_QUESTION.search(raw):
            continue
        said = _said_state(raw)
        if said is not None:
            state = said
    return "open" if state == "unknown" and has_goal else state


def _denied_by_source(slot_kind: str, text: str, candidates) -> bool:
    """Whether every quoted source is a human message explicitly refused by its prepared semantic verdict."""
    return bool(candidates) and all(
        source_origin(source) == "human_direct"
        and resume_support_verdict(slot_kind, text, source) is not None
        and _resume_verdict_decision(slot_kind, text, source) is False
        for source in candidates
    )


def _quoted_sources(
    by_ref, refs, text: str, missing: str, omitted: str, *, authority: tuple[str, str] | None = None
) -> list:
    """The cited sources that quote ``text`` with its qualifiers; settled semantic refusals precede qualifier errors."""
    candidates = [by_ref[ref] for ref in refs if ref in by_ref and text in _resume_text(by_ref[ref])]
    if not candidates:
        raise ContractError("DERIVATION_INVALID", missing)
    if authority is not None and _denied_by_source(authority[0], text, candidates):
        raise ContractError("DERIVATION_INVALID", _resume_rejection_field(authority[0], text, candidates, authority[1]))
    candidates = [s for s in candidates if preserves_qualifiers(_resume_text(s), text)]
    if not candidates:
        raise ContractError("DERIVATION_INVALID", omitted)
    return candidates


def _resume_verdict_decision(slot_kind: str, text: str | None, source) -> bool | None:
    """Return True/False when a semantic judge settles the item, or None for offline fallback."""
    verdict = resume_support_verdict(slot_kind, text, source) if text else None
    if text is None or verdict is None:
        return False if requires_semantic_judge() else None
    if verdict.state != "supported" or not is_nine_key_verdict(verdict) or verdict.attribution != "author":
        return False
    polarity, acts, timings = _RESUME_VERDICT_RULES[slot_kind]
    return (
        (polarity is None or verdict.polarity == polarity)
        and polarity_preserved(verdict, text)
        and verdict.scope in _RESUME_SCOPES
        and verdict.act in acts
        and verdict.timing in timings
    )


def _resume_rejection_field(slot_kind: str, text: str, candidates, default_field: str) -> str:
    """Name judge input-budget refusal explicitly when an otherwise eligible source exceeded budget."""
    require_no_gaps = default_field != "goal_authority"
    for source in candidates:
        if require_no_gaps and source.capture_gaps:
            continue
        verdict = resume_support_verdict(slot_kind, text, source)
        if verdict is not None and verdict.state == "unavailable_input_budget":
            return "resume_support_input_budget"
    return default_field


def _is_interrogative_sentence(sentences: tuple[str, ...]) -> bool:
    """Whether any cited authored sentence explicitly ends with question punctuation."""
    return any(s.rstrip(" \t\r\"'“”’）)").endswith(("?", "？")) for s in sentences)


def _states_goal(source, text: str | None = None) -> bool:
    """Whether a source can state a work goal: the person's own complete message, neither asked nor unsettled.

    A consolidation proposal may only restate a user's own stated goal. Assistant narration, tool output, quotations,
    fenced/blockquoted text, and hypotheses cannot create a work obligation or turn plain chat into a work episode.
    When a 9-key semantic verdict is present, pragmatic intent is decided by that verdict rather than language verb
    lists; without a judge (offline fallback), conservative structural/textual guards stay active.
    """
    if source_origin(source) != "human_direct" or source.event["capture_state"] != "complete":
        return False
    authored = _resume_text(source)
    sentences = _authored_sentences(authored, text)
    if not sentences or _is_interrogative_sentence(sentences):
        return False
    decided = _resume_verdict_decision("work_directive", text, source)
    if decided is not None:
        return decided
    if UNSETTLED.search(authored) or REPORTED_SPEECH.search(authored):
        return False
    return not any(AUTHORITY_QUESTION.search(sentence) for sentence in sentences)


def _asks_for_work(source, text: str) -> bool:
    """Whether a source can make ``text`` the work goal: a goal it states that asks for something to be done.

    A directive read as a denial ("hold the report for now") may stand as a next step or a decision. As the goal it
    would replace the work the task is about with something not to be done.
    """
    verdict = resume_support_verdict("work_directive", text, source)
    return _states_goal(source, text) and (verdict is None or verdict.polarity != "negative")


def _authorizes_entry(field: str, text: str, source) -> bool:
    """Whether a source can authorize a decision (the person's own message) or verified progress (also a tool's
    observation): complete, neither asked nor unsettled, and for progress only where every clause quoting it says it
    is finished."""
    origin = source_origin(source)
    if (
        origin not in ({"human_direct"} if field == "decisions" else {"human_direct", "tool_observation"})
        or source.capture_gaps
        or source.event["capture_state"] != "complete"
    ):
        return False
    # Include local comma clause to catch trimmed negation while
    # permitting one sentence's separate finished/open clauses.
    authored = _resume_text(source)
    sentences = _authored_sentences(authored, text) if origin == "human_direct" else (authored,)
    if not sentences:
        return False
    if origin == "human_direct":
        if _is_interrogative_sentence(sentences):
            return False
        slot_kind = "decision" if field == "decisions" else "verified_progress"
        decided = _resume_verdict_decision(slot_kind, text, source)
        if decided is not None:
            return decided
    if UNSETTLED.search(authored) or (origin == "human_direct" and REPORTED_SPEECH.search(authored)):
        return False
    if any(AUTHORITY_QUESTION.search(sentence) for sentence in sentences):
        return False
    clauses = [
        c for sentence in sentences for c in re.split(r"[，,;；。.!?！？\n]", sentence) if text.rstrip("。.!") in c
    ]
    contexts = clauses or list(sentences)
    return not (field == "verified_progress" and any(UNFINISHED.search(c) or not FINISHED.search(c) for c in contexts))


def _asks_step(source, text: str | None = None) -> bool:
    """Whether a source can ask for a next step: the person's own complete message without gaps, neither unsettled
    nor asked."""
    return not source.capture_gaps and _states_goal(source, text)


def qualify_resume(proposal, sources) -> None:
    """Require extractive support and preserve report/observation distinctions.

    Semantic reformulation is left to the answering host. This intermediate
    structure retains the quoted claims and does not invent verified progress.
    """
    by_ref = {f"{s.ref}@{s.revision}": s for s in sources}
    refs = proposal["evidence_refs"]
    if proposal["source_watermark"] != source_watermark(refs):
        raise ContractError("DERIVATION_INVALID", "source_watermark")
    for field in ("goal", "decisions", "verified_progress", "open_items", "blockers"):
        values = [proposal[field]] if field == "goal" else proposal[field]
        authority = _RESUME_AUTHORITY.get(field)
        for item in values:
            candidates = _quoted_sources(
                by_ref,
                item["evidence_refs"],
                item["text"],
                "resume_text_support",
                "resume_qualifier_omitted",
                authority=authority,
            )
            if authority is None:
                continue
            slot_kind, default_field = authority
            ok = (
                any(_asks_for_work(source, item["text"]) for source in candidates)
                if field == "goal"
                else any(_authorizes_entry(field, item["text"], source) for source in candidates)
            )
            if not ok:
                raise ContractError(
                    "DERIVATION_INVALID", _resume_rejection_field(slot_kind, item["text"], candidates, default_field)
                )
    step = proposal["next_step"]
    if step is not None:
        basis = proposal["next_step_basis"]
        step_authority = (
            ("work_directive", "next_step_authority") if basis in {"user_requested", "existing_plan"} else None
        )
        supporting = _quoted_sources(
            by_ref, refs, step, "next_step_support", "next_step_qualifier_omitted", authority=step_authority
        )
        if step_authority is not None and not any(_asks_step(s, step) for s in supporting):
            raise ContractError(
                "DERIVATION_INVALID", _resume_rejection_field("work_directive", step, supporting, "next_step_authority")
            )
