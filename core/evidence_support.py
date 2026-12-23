"""Source-bound semantic support receipts; model verdicts never grant authority.

Receipts exist only during publication. They bind the complete proposal and source
contents, so a changed quote, revision or source cannot reuse a prior judgement.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ..contracts import positioned_evidence as positioned
from ..contracts import validate_evidence_positions as validate_positions

EVIDENCE_INSUFFICIENT_REASON = "evidence_support_unavailable"


@dataclass(frozen=True)
class SupportVerdict:
    """One bounded support answer, optional merge target, and optional structured semantic traits."""

    fingerprint: str
    state: str
    target_ref: str | None = None
    target_revision: int | None = None
    action: str = "new"
    failure_code: str | None = None
    attribution: str | None = None
    polarity: str | None = None
    scope: str | None = None
    act: str | None = None
    timing: str | None = None
    judge_attempted: bool = False
    conditions: tuple[str, ...] | None = None
    claim_denial: str | None = None


_VERDICTS: ContextVar[tuple[SupportVerdict, ...]] = ContextVar("evidence_support", default=())
_SUPPORT_ACTIVE: ContextVar[bool] = ContextVar("evidence_support_active", default=False)
_JUDGE_REQUIRED: ContextVar[bool] = ContextVar("evidence_support_judge_required", default=False)


def has_active_support() -> bool:
    """Whether execution is inside an active ``using_support`` publication context."""
    return _SUPPORT_ACTIVE.get()


def requires_semantic_judge() -> bool:
    """Whether the active publication context configured a semantic judge and must fail closed without a verdict."""
    return _JUDGE_REQUIRED.get()


def is_nine_key_verdict(verdict: SupportVerdict | None) -> bool:
    """Whether ``verdict`` carries all five structured semantic traits (complete 9-key verdict)."""
    return (
        verdict is not None
        and verdict.attribution is not None
        and verdict.polarity is not None
        and verdict.scope is not None
        and verdict.act is not None
        and verdict.timing is not None
    )


def polarity_preserved(verdict: SupportVerdict, *fields: str) -> bool:
    """Whether the stored ``fields`` take the stance their source takes.

    ``polarity`` is the judge's reading of the source. ``claim_denial`` is the denying or limiting wording a second
    reading, which never saw the source, copied out of the stored fields: "only A4" rules out the rest, so either
    reading of it is fair. It counts only when the fields really hold it, so a prohibition or a limit that was dropped
    or reversed leaves nothing to show, in any language or phrasing.
    """
    copied = _unspaced(verdict.claim_denial or "")
    return verdict.polarity != "negative" or (bool(copied) and copied in _unspaced("".join(fields)))


def is_settled_intention(proposal) -> bool:
    """Whether a proposal carries its stance in ``intention.state`` instead of its wording."""
    return proposal["kind"] == "intention" and (proposal.get("intention") or {}).get("state") != "pending"


def stored_wording(proposal) -> tuple[str, ...]:
    """The fields a stored assertion is read back from."""
    steps = (proposal.get("procedure") or {}).get("method", ())
    return (proposal["subject"], proposal["predicate"], proposal["value_text"], *steps)


def _unspaced(text: str) -> str:
    """A spelling key under which wording that runs from one field into the next is still found."""
    return "".join(unicodedata.normalize("NFC", text).split()).casefold()


def support_fingerprint(proposal, contents) -> str:
    """Bind the answer to all cited source contents and the exact proposal."""
    evidence = [
        (span["source_ref"], span["source_revision"], contents.get((span["source_ref"], span["source_revision"])))
        for span in proposal["evidence_spans"]
    ]
    material = json.dumps([proposal, evidence], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode()).hexdigest()


@contextmanager
def using_support(verdicts, *, judge_required: bool = False):
    """Limit prepared verdicts to one publication transaction, restoring nested contexts."""
    token = _VERDICTS.set(tuple(verdicts))
    active_token = _SUPPORT_ACTIVE.set(True)
    judge_token = _JUDGE_REQUIRED.set(bool(judge_required))
    try:
        yield
    finally:
        _JUDGE_REQUIRED.reset(judge_token)
        _SUPPORT_ACTIVE.reset(active_token)
        _VERDICTS.reset(token)


def support_verdict(proposal, roots) -> SupportVerdict | None:
    """Read only a receipt matching this proposal and these live source versions."""
    contents = {(root.ref, root.revision): root.content for root in roots}
    return support_for_contents(proposal, contents)


def support_for_contents(proposal, contents) -> SupportVerdict | None:
    """Match a receipt when dependent assistant slices accompany a human root."""
    fingerprint = support_fingerprint(proposal, contents)
    return next((verdict for verdict in _VERDICTS.get() if verdict.fingerprint == fingerprint), None)


def resume_support_fingerprint(slot_kind: str, text: str, source_ref: str, source_revision: int, content: str) -> str:
    """Bind a resume-item semantic verdict to the exact slot kind, quote text, and live source content."""
    material = json.dumps(
        ["resume", slot_kind, text, source_ref, source_revision, content],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode()).hexdigest()


def resume_support_verdict(slot_kind: str, text: str, source) -> SupportVerdict | None:
    """Read only a prepared verdict matching this resume slot, quoted text, and live source version."""
    content = source.event["content"]
    fingerprint = resume_support_fingerprint(slot_kind, text, source.ref, source.revision, content)
    return next((verdict for verdict in _VERDICTS.get() if verdict.fingerprint == fingerprint), None)


__all__ = [
    "EVIDENCE_INSUFFICIENT_REASON",
    "SupportVerdict",
    "has_active_support",
    "is_nine_key_verdict",
    "is_settled_intention",
    "polarity_preserved",
    "stored_wording",
    "positioned",
    "requires_semantic_judge",
    "resume_support_fingerprint",
    "resume_support_verdict",
    "support_fingerprint",
    "support_for_contents",
    "support_verdict",
    "using_support",
    "validate_positions",
]
