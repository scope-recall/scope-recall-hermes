"""Candidate evaluation attempts, provider errors and fenced verdicts.

Owned by the worker drain; model calls stay outside SQLite transactions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, TypeVar, cast

from ..contracts import ClaimProposal, ContractError, validate_evidence_positions
from . import private
from .candidate_lifecycle import (
    CandidateEvaluationSnapshot,
    CandidateEvaluator,
    CandidateSnapshot,
    candidate_identity_restored,
    candidate_model_subject,
    verified_human_principal_refs,
)
from .candidate_tables import UNRESOLVED_SUBJECT_REASON
from .claim_normalization import normalize_frame
from .claims import bind_claim_subject, evidence_refs, evidence_span_context, literal_statement_supported
from .consolidate import candidate_evidence_sources
from .entry_control import paused_since, sources_paused
from .evidence_question import evidence_text, rooted_verdict
from .evidence_support import (
    EVIDENCE_INSUFFICIENT_REASON,
    SupportVerdict,
    positioned,
    support_fingerprint,
    using_support,
)
from .failure_policy import BUDGET_PAUSE_ERRORS
from .failure_retry import validation_feedback
from .memory_instruction import (
    intersect_instruction_kinds,
    latest_instruction,
    latest_instruction_kinds,
    using_memory_instruction,
)
from .mutate import apply_claim, validate_claims
from .source_qualification import condition_supports_value
from .source_records import StoredSource
from .work_storage import _lease_remaining
from .worker_consolidation import decode_consolidation_result
from .worker_outcomes import (
    DerivationFence,
    budget_left,
    claim_versions_mark,
    claims_changed,
    deadline_result,
    defer_model_pass,
    derivation_changed,
    model_failure,
    provider_prepare_budget,
    read_derivation_fence,
    stale_result,
    work_result,
)

_CANDIDATE_WRITEBACK_S = 2.0
_MIN_CANDIDATE_MODEL_S = 0.1


def _candidate_verdict(storage, clock, context, item, *, code: str, started: float, budget: float, mutate):
    """Record one fenced candidate outcome; ``mutate(tx, now)`` picks the transition."""
    if budget_left(started, clock, budget) <= 0:
        return deadline_result(storage, context, item)
    with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        now = clock.utc_now()
        if not tx.work._verify_lease(*item.lease, now=now):
            return stale_result(tx, item, code)
        return work_result(mutate(tx, now), error_code=code)


def _candidate_failure(
    verdict,
    item,
    *,
    code: str,
    field: str | None = None,
    budget_pause: bool = False,
    validation_code: str | None = None,
):
    eval_id = item.subject_revision
    safe_field = validation_feedback(validation_code or code, field)["field"] if field else None

    def mutate(tx, now):
        if budget_pause:
            return tx.candidates.defer_budget(eval_id, item, now=now, code=code)
        return tx.candidates.fail(eval_id, item, now=now, code=code, field=safe_field, validation_code=validation_code)

    return verdict(code=code, mutate=mutate)


class _StaleCandidateWrite(Exception):
    """Abort a verdict write transaction when completing the work item loses its lease."""

    def __init__(self, mutation) -> None:
        self.outcome = work_result(mutation)
        super().__init__(self.outcome)


def _defer_short_candidate_lease(tx, item, now, *, began: bool = False):
    """Refund the claim when its remaining window cannot support a request."""
    code = "lease_ending"
    mutation = tx.work.defer_without_attempt(*item.lease, now=now, error_code=code, seconds=1)
    if mutation.disposition != "stale" and began:
        tx.candidates._release_attempt(item.subject_revision, code, code)
    return mutation


def _prepare_candidate_verdict(tx, item, current, value, live_sources, *, allowed_kinds=None):
    """Normalize and validate the candidate proposal before any write or support."""
    validated = validate_claims(tx, value, item.scope_id, ungrounded_values=[])
    if not validated["claim_proposals"]:
        return None
    proposal = validated["claim_proposals"][0]
    if allowed_kinds is not None and proposal["kind"] not in allowed_kinds:
        return None
    roots = tx.claims.roots(evidence_refs(proposal))
    proposal = normalize_frame(proposal, roots)
    expected_candidate = replace(
        current.candidate,
        payload=normalize_frame(current.candidate.payload, tx.claims.roots(evidence_refs(current.candidate.payload))),
    )
    authorized_sources = tuple(source for source in live_sources if source is not None)
    proposal = cast(ClaimProposal, candidate_identity_restored(expected_candidate, authorized_sources, proposal))
    texts = {(s.ref, s.revision): evidence_text(s) for s in authorized_sources}
    quoted = [
        (texts[k], sp["quote"])
        for sp in proposal["evidence_spans"]
        if (k := (sp["source_ref"], sp["source_revision"])) in texts
    ]
    if not rooted_verdict(proposal, quoted):
        return None
    orig_conds, conditions, dropped = current.candidate.payload["conditions"], proposal["conditions"], False
    if all(c in conditions for c in orig_conds):
        source_text = "\n".join(
            evidence_span_context(r.content, sp)
            for r in roots
            if r.capture_state == "complete" and not r.capture_gaps
            for sp in proposal["evidence_spans"]
            if (sp["source_ref"], sp["source_revision"]) == (r.ref, r.revision)
        )
        kept = [
            c for c in conditions if c in orig_conds or condition_supports_value(source_text, c, proposal["value_text"])
        ]
        if dropped := len(kept) != len(conditions):
            proposal = cast(ClaimProposal, {**proposal, "conditions": kept})
    return proposal, roots, expected_candidate, authorized_sources, dropped, positioned(proposal)


def _needs_fresh_evidence(tx, evaluation: CandidateEvaluationSnapshot) -> bool:
    """Skip repeat extraction when no new source can change a settled positioned restriction."""
    candidate = evaluation.candidate
    if not positioned(candidate.payload):
        return False
    original = {(span["source_ref"], span["source_revision"]) for span in candidate.payload["evidence_spans"]}
    if not original.issuperset(evaluation.evidence_refs):
        return False
    version = tx.claims.version(candidate.ref, candidate.revision)
    return version is not None and version.state == "proposed" and not version.reason.startswith("evidence_support_")


def _allows_literal_review(tx, candidate: CandidateSnapshot, proposal) -> bool:
    """Prevent re-extraction on unchanged evidence from erasing an earlier semantic ruling."""
    version = tx.claims.version(candidate.ref, candidate.revision)
    if version is None:
        return False
    if version.reason == EVIDENCE_INSUFFICIENT_REASON:
        return True
    if version.reason.startswith("evidence_support_"):
        return False
    return not positioned(candidate.payload) or _candidate_has_new_evidence(candidate.payload, proposal)


def _apply_verdict(tx, item, current, value, live_sources, now, *, support=None, allowed_kinds=None):
    """Apply a decoded proposal and report whether an added condition was dropped."""
    prepared = _prepare_candidate_verdict(tx, item, current, value, live_sources, allowed_kinds=allowed_kinds)
    if prepared is None:
        return None
    proposal, roots, expected_candidate, authorized_sources, dropped_condition, is_positioned = prepared
    human_target = expected_candidate.payload.get("subject") in verified_human_principal_refs(authorized_sources)
    contents = {(source.ref, source.revision): source.event["content"] for source in authorized_sources}
    judge_required = support is not None
    if support is None:
        if not _allows_literal_review(tx, current.candidate, proposal):
            return None
        verdicts: tuple[SupportVerdict, ...] = ()
        if is_positioned:
            literal_pref = (
                human_target
                and proposal["kind"] == "preference"
                and any(proposal["value_text"] in span["quote"] for span in proposal["evidence_spans"])
            )
            if positioned(current.candidate.payload) and not (
                literal_statement_supported(proposal, roots) or literal_pref
            ):
                return None
            verdicts = (SupportVerdict(support_fingerprint(proposal, contents), "supported"),)
    else:
        if not is_positioned:
            return None
        verdicts = tuple(r for r in support if r.fingerprint == support_fingerprint(proposal, contents))
        if not verdicts:
            return None
    if human_target:
        _, _, binding_issue = bind_claim_subject(
            cast(ClaimProposal, proposal),
            roots,
            semantic_support=is_positioned and judge_required,
            verdict=verdicts[0] if (judge_required and verdicts) else None,
        )
        if binding_issue is not None:
            return None
    try:
        with using_support(verdicts, judge_required=judge_required):
            with tx.savepoint():
                applied = apply_claim(tx, proposal, item.scope_id, now, allowed_kinds=allowed_kinds)
    except ContractError as exc:
        if exc.code == "DERIVATION_INVALID" and exc.field == "allowed_kinds":
            return None
        raise
    applied_version = tx.claims.version(applied.ref, applied.revision)
    if applied_version is None or applied_version.payload.get("subject") != expected_candidate.payload.get("subject"):
        raise ContractError("DERIVATION_INVALID", "candidate_subject_binding")
    return applied, dropped_condition


def _live_evidence(tx, evaluation):
    """The sources an evaluation cites when every one is still there, unsuppressed and live; None when the
    candidate's authority is gone (the evaluation, a source, or a source's liveness)."""
    if evaluation is None:
        return None
    sources = tuple(tx.source(ref, revision) for ref, revision in evaluation.evidence_refs)
    if any(source is None or source.suppressed for source in sources):
        return None
    evidence_sources = tuple(source for source in sources if source is not None)
    for source in evidence_sources:
        try:
            tx.claims.require_live_source(source.ref, source.revision)
        except ContractError:
            return None
    return evidence_sources


def _record_verdict(
    tx,
    item,
    attempt,
    value,
    result_digest: str,
    now: str,
    *,
    support=None,
):
    """Record the model's verdict on a candidate, in the transaction that re-checked the lease: obsolete when the
    candidate, its evidence or anything it was judged on changed during the call; else the claim the verdict
    supports, if any, applied and the evaluation completed."""
    evaluation, dependencies = attempt.evaluation, attempt.dependencies
    if paused_since(tx, dependencies.entries or {}):
        return work_result(
            tx.candidates.defer_entry(evaluation.evaluation_id, item, now=now), error_code="entry_paused"
        )
    current = tx.candidates.evaluation(evaluation.evaluation_id)
    live_sources = tuple(tx.source(ref, rev) for ref, rev in current.evidence_refs) if current is not None else ()
    obsolete_reason = (
        "authority_revoked"
        if current is None or any(s is None or s.suppressed for s in live_sources)
        else "memory_epoch_changed"
        if current.memory_epoch != dependencies.memory_epoch or derivation_changed(tx, dependencies) is not None
        else None
    )
    if obsolete_reason is not None:
        return work_result(
            tx.candidates.obsolete(evaluation.evaluation_id, item, now=now, reason=obsolete_reason),
            error_code=obsolete_reason,
        )
    assert current is not None
    mark = claim_versions_mark(tx)
    effective_kinds = intersect_instruction_kinds(attempt.allowed_kinds, latest_instruction_kinds(tx, item.scope_id))
    try:
        verdict = _apply_verdict(
            tx, item, current, value, live_sources, now, support=support, allowed_kinds=effective_kinds
        )
    except ContractError as exc:
        if claims_changed(tx, dependencies, until=mark):
            raise ContractError("VERSION_CONFLICT", "memory_epoch") from exc
        raise
    if verdict is None:
        return work_result(
            tx.candidates.complete(
                evaluation.evaluation_id,
                item,
                now=now,
                state="waiting_evidence",
                reason="insufficient_evidence",
                result_digest=result_digest,
            )
        )
    applied, dropped_condition = verdict
    if claims_changed(tx, dependencies, until=mark, claim_refs={applied.ref, current.candidate.ref}):
        raise ContractError("VERSION_CONFLICT", "memory_epoch")
    lifecycle_state = "resolved" if applied.state == "active" else "waiting_evidence"
    reason = (
        "unsupported_added_condition_dropped"
        if dropped_condition
        else ("fact_active" if lifecycle_state == "resolved" else "evaluated_waiting_evidence")
    )
    mutation = tx.candidates.complete(
        evaluation.evaluation_id, item, now=now, state=lifecycle_state, reason=reason, result_digest=result_digest
    )
    if mutation.disposition == "stale":
        raise _StaleCandidateWrite(mutation)
    applied_head = tx.claims.version(applied.ref, applied.revision)
    if (applied.ref, applied.revision) != (
        current.candidate.ref,
        current.candidate.revision,
    ) and applied_head.current_revision == applied.revision:
        tx.candidates.register(
            applied.ref,
            applied.revision,
            observed_at=now,
            rule_version=current.candidate.rule_version,
            schedule_initial=False,
        )
        tx.candidates.inherit_answer(current, applied.revision, now=now, target_ref=applied.ref)
    return work_result(mutation)


_T = TypeVar("_T")


def _coerce_unpromoted_verdict(raw: _T) -> _T | str:
    """Treat a single unspanned or empty candidate verdict item as an explicit insufficient-evidence {}."""
    if type(raw) is not str:
        return raw
    encoded = raw.strip()
    if encoded.startswith("```"):
        lines = encoded.splitlines()
        if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"} and lines[-1].strip() == "```":
            encoded = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(encoded)
    except ValueError:
        return raw
    if not isinstance(parsed, dict) or parsed.get("resume_proposals") or parsed.get("reference_proposals"):
        return raw
    claims = parsed.get("claim_proposals")
    if isinstance(claims, list) and len(claims) == 1:
        only = claims[0]
        if only is None or (isinstance(only, dict) and (not only or only.get("evidence_spans") in (None, []))):
            return "{}"
    return raw


@dataclass(frozen=True)
class _CandidateAttempt:
    """Inputs pinned by the evaluation's at-most-once fence."""

    evaluation: CandidateEvaluationSnapshot
    evidence: tuple[StoredSource, ...]
    dependencies: DerivationFence
    feedback: dict | None
    model_end: float
    lease_until: str | None
    allowed_kinds: tuple[str, ...] | None = None
    review: dict[str, Any] | None = None
    instruction: Any = None


def _candidate_review_value(tx, evaluation, evidence) -> dict[str, Any] | None:
    """The candidate's own original assertion, when its original review was left incomplete."""
    candidate = evaluation.candidate
    version = tx.claims.version(candidate.ref, candidate.revision)
    if version is None or version.state != "proposed" or version.reason != EVIDENCE_INSUFFICIENT_REASON:
        return None
    payload = version.payload
    refs = {(s.ref, s.revision) for s in evidence}
    if (
        not positioned(payload)
        or {(sp["source_ref"], sp["source_revision"]) for sp in payload["evidence_spans"]} != refs
    ):
        return None
    try:
        validate_evidence_positions(payload, {(s.ref, s.revision): s.event["content"] for s in evidence})
    except ContractError:
        return None
    if (subject := candidate_model_subject(candidate, evidence)) is None:
        return None
    return {
        "protocol_version": "1.1",
        "source_refs": [f"{s.ref}@{s.revision}" for s in evidence],
        "claim_proposals": [dict(payload, subject=subject)],
        "resume_proposals": [],
        "reference_proposals": [],
    }


def _start_candidate_attempt(tx, clock, item, *, started, budget):
    """Settle deterministic outcomes and claim an attempt only if a model request fits."""
    now = clock.utc_now()
    if not tx.work._verify_lease(*item.lease, now=now):
        return stale_result(tx, item)
    if tx.candidates.retire_unresolved_evaluation(item.subject_revision, now=now):
        return "obsolete", UNRESOLVED_SUBJECT_REASON, "obsolete"
    evaluation = tx.candidates.evaluation(item.subject_revision)
    evidence = _live_evidence(tx, evaluation)
    if evaluation is None or evidence is None:
        code = "authority_revoked"
        return work_result(tx.candidates.obsolete(item.subject_revision, item, now=now, reason=code), error_code=code)
    if sources_paused(tx, evidence):
        settled = tx.work.defer_without_attempt(*item.lease, now=now, error_code="entry_paused", seconds=60)
        return work_result(settled, error_code="entry_paused")
    settled = tx.candidates.settle_without_model(evaluation, item, evidence, now=now)
    if settled is None and _needs_fresh_evidence(tx, evaluation):
        settled = tx.candidates.complete(
            evaluation.evaluation_id,
            item,
            now=now,
            state="waiting_evidence",
            reason="insufficient_evidence",
            result_digest=None,
        )
    if settled is not None:
        return work_result(settled)
    dependencies = read_derivation_fence(tx, scope_id=item.scope_id, sources=evidence)
    feedback = tx.work.derivation_feedback(item.work_id)
    until = tx._check().execute("SELECT lease_until FROM work_items WHERE work_id=?", (item.work_id,)).fetchone()[0]
    now, tick = clock.utc_now(), clock.monotonic()
    model_end = started + provider_prepare_budget(clock, started, budget)
    if until is not None:
        model_end = min(model_end, tick + _lease_remaining(until, now) - _CANDIDATE_WRITEBACK_S)
    if evaluation.model_attempted_at is None and model_end - tick < _MIN_CANDIDATE_MODEL_S:
        return work_result(_defer_short_candidate_lease(tx, item, now), error_code="lease_ending")
    if not tx.candidates.begin_model_attempt(evaluation.evaluation_id, *item.lease, now=now):
        code = "candidate_attempt_interrupted"
        return work_result(tx.candidates.fail(evaluation.evaluation_id, item, now=now, code=code), error_code=code)
    return _CandidateAttempt(
        evaluation,
        evidence,
        dependencies,
        feedback,
        model_end,
        until,
        latest_instruction_kinds(tx, item.scope_id),
        _candidate_review_value(tx, evaluation, evidence),
    )


def process_candidate_evaluation(
    storage,
    clock,
    context,
    item,
    *,
    evaluator: CandidateEvaluator,
    started: float,
    budget: float,
) -> tuple[str, str | None, str]:
    """Evaluate one snapshot; only explicit provider rejection can retry."""
    # The evaluation id is the subject revision of the work item.
    verdict = partial(_candidate_verdict, storage, clock, context, item, started=started, budget=budget)
    fail = partial(_candidate_failure, verdict, item)
    deferred = defer_model_pass(storage, clock, context, item, evaluator, started=started, budget=budget)
    if deferred is not None:
        return deferred

    with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
        attempt = _start_candidate_attempt(tx, clock, item, started=started, budget=budget)
    if isinstance(attempt, tuple):
        return attempt
    # The committed attempt fence prevents a replacement lease from calling again after a crash.
    evaluation, evidence_sources, dependencies = attempt.evaluation, attempt.evidence, attempt.dependencies
    review_value = review_support = model_sources = raw = judge = None

    def check_blocked():
        return private.outbound_blocked(
            storage, clock, context, sources=evidence_sources, claims=(evaluation.candidate,)
        )

    try:
        repair = {"validation_feedback": attempt.feedback} if attempt.feedback is not None else {}
        blocked = check_blocked()
        with storage.read(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
            interrupted = paused_since(tx, dependencies.entries or {})
            attempt = replace(attempt, instruction=latest_instruction(tx, item.scope_id))
        if blocked:
            return fail(code="private_mode", budget_pause=True)
        if interrupted:
            return verdict(
                code="entry_paused",
                mutate=lambda tx, now: tx.candidates.defer_entry(evaluation.evaluation_id, item, now=now),
            )
        with using_memory_instruction(attempt.instruction), private.using_outbound_check(check_blocked):
            request_seconds = _candidate_request_seconds(attempt, clock)
            if request_seconds < _MIN_CANDIDATE_MODEL_S:
                return verdict(
                    code="lease_ending",
                    mutate=lambda tx, now: _defer_short_candidate_lease(tx, item, now, began=True),
                )
            judge = getattr(evaluator, "judge", None)
            if attempt.review is not None and callable(judge):
                if support := _review_candidate_support(
                    storage, clock, context, item, attempt, attempt.review, judge, (started, budget)
                ):
                    review_value, review_support = attempt.review, support
            if review_value is None:
                model_sources = candidate_evidence_sources(evaluation.candidate, evidence_sources)
                raw = evaluator.evaluate_candidate(
                    evaluation.candidate, model_sources, remaining_seconds=request_seconds, **repair
                )
    except ContractError as exc:
        code = (exc.code or "candidate_evaluation_failed").lower()
        return fail(code=code, field=exc.field, budget_pause=code in BUDGET_PAUSE_ERRORS)
    except Exception as exc:  # noqa: BLE001 - provider implementations can raise arbitrary transport errors.
        code = model_failure(exc)[1]
        return fail(code=code, budget_pause=code in BUDGET_PAUSE_ERRORS)
    timing = (started, budget)
    return (
        _write_candidate_verdict(storage, clock, context, item, attempt, review_value, review_support, timing)
        if review_value is not None
        else _publish_candidate_verdict(
            storage, clock, context, item, attempt, (model_sources, raw, judge), timing, verdict
        )
    )


def _candidate_request_seconds(attempt, clock):
    request_seconds = attempt.model_end - clock.monotonic()
    if attempt.lease_until is not None:
        request_seconds = min(
            request_seconds, _lease_remaining(attempt.lease_until, clock.utc_now()) - _CANDIDATE_WRITEBACK_S
        )
    return request_seconds


def _candidate_has_new_evidence(candidate_payload, proposal):
    original = {(span["source_ref"], span["source_revision"]) for span in candidate_payload.get("evidence_spans") or ()}
    return any(
        (span["source_ref"], span["source_revision"]) not in original for span in proposal.get("evidence_spans") or ()
    )


def _support_failure(support):
    for verdict in support or ():
        if verdict.failure_code:
            return verdict.failure_code
        if verdict.judge_attempted and verdict.state == "unavailable":
            return "derivation_invalid"
    return None


def _review_candidate_support(storage, clock, context, item, attempt, value, judge, timing):
    """Review cited evidence outside every write transaction; return None only when no judge is configured."""
    evaluation = attempt.evaluation
    if not callable(judge):
        return None
    started, budget = timing
    with storage.read(context, remaining_seconds=max(0.001, budget_left(started, clock, budget))) as tx:
        current = tx.candidates.evaluation(evaluation.evaluation_id)
        if current is None:
            return ()
        live_sources = tuple(tx.source(ref, revision) for ref, revision in current.evidence_refs)
        if any(source is None for source in live_sources):
            return ()
        version = tx.claims.version(current.candidate.ref, current.candidate.revision)
        allowed = intersect_instruction_kinds(attempt.allowed_kinds, latest_instruction_kinds(tx, item.scope_id))
        prepared = _prepare_candidate_verdict(tx, item, current, value, live_sources, allowed_kinds=allowed)
        if prepared is None or not prepared[5]:
            return ()
        proposal = prepared[0]
        if (
            value is not attempt.review
            and not (version is not None and version.reason == EVIDENCE_INSUFFICIENT_REASON)
            and not _candidate_has_new_evidence(current.candidate.payload, proposal)
        ):
            return ()
        review_sources = tuple(source for source in live_sources if source is not None)
    seconds = _candidate_request_seconds(attempt, clock)
    if seconds < _MIN_CANDIDATE_MODEL_S:
        return (SupportVerdict("", "unavailable_transient", failure_code="timeout", judge_attempted=True),)
    from .semantic_proposals import prepare_support

    with private.using_outbound_check(
        lambda: private.outbound_blocked(
            storage, clock, context, sources=review_sources, claims=(evaluation.candidate,)
        )
    ):
        return prepare_support({"claim_proposals": [proposal]}, review_sources, judge, remaining_seconds=seconds)


def _publish_candidate_verdict(storage, clock, context, item, attempt, response, timing, verdict):
    """Decode the provider result and publish it through the original lease and derivation fence."""
    evaluation, (model_sources, raw, judge) = attempt.evaluation, response
    fail = partial(_candidate_failure, verdict, item)
    try:
        value = decode_consolidation_result(
            _coerce_unpromoted_verdict(raw), model_sources, candidate=evaluation.candidate
        )
    except (ContractError, ValueError, TypeError, json.JSONDecodeError) as exc:
        contract = isinstance(exc, ContractError)
        return fail(
            code="derivation_invalid",
            field=exc.field if contract else "json_envelope",
            validation_code=exc.code if contract else "INPUT_INVALID",
        )
    try:
        with using_memory_instruction(attempt.instruction):
            support = _review_candidate_support(storage, clock, context, item, attempt, value, judge, timing)
    except ContractError as exc:
        code = (exc.code or "candidate_evaluation_failed").lower()
        return fail(code=code, field=exc.field, budget_pause=code in BUDGET_PAUSE_ERRORS)
    return _write_candidate_verdict(storage, clock, context, item, attempt, value, support, timing)


def _write_candidate_verdict(storage, clock, context, item, attempt, value, support, timing):
    started, budget = timing
    verdict = partial(_candidate_verdict, storage, clock, context, item, started=started, budget=budget)
    fail = partial(_candidate_failure, verdict, item)
    failure = _support_failure(support)
    if failure is not None:
        return fail(code=failure, budget_pause=failure in BUDGET_PAUSE_ERRORS)
    result_digest = hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    try:
        with storage.write(context, remaining_seconds=budget_left(started, clock, budget)) as tx:
            now = clock.utc_now()
            if not tx.work._verify_lease(*item.lease, now=now):
                return stale_result(tx, item)
            return _record_verdict(tx, item, attempt, value, result_digest, now, support=support)
    except _StaleCandidateWrite as exc:
        return exc.outcome
    except ContractError as exc:
        code = exc.code or "DERIVATION_INVALID"
        if code in {"SOURCE_MISSING", "VERSION_CONFLICT", "ACCESS_DENIED"}:
            reason = "memory_epoch_changed" if exc.field == "memory_epoch" else "authority_revoked"
            return verdict(
                code=reason,
                mutate=lambda tx, now: tx.candidates.obsolete(item.subject_revision, item, now=now, reason=reason),
            )
        return fail(code=code.lower(), field=exc.field)
