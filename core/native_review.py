"""Owner-review claim submission from one verified native request attachment."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from ..contracts import ContractError, nfkc_letters_and_digits, proposal_value_in_evidence, utc_timestamp
from . import private
from .claims import STATED_VALUE_KINDS
from .entry_control import capture_refusal
from .injection_guard import blocked_refs
from .language_resources import model_consolidation_schema
from .memory_instruction import latest_instruction_kinds
from .mutate import apply_claim, validate_claims
from .review_policy import PENDING, policy

_CLAIM_FIELDS = ("kind", "subject", "predicate", "value_text", "conditions", "statement_kind")
_OPTIONAL_FIELDS = ("valid_from", "valid_to")
_ALLOWED_FIELDS = frozenset((*_CLAIM_FIELDS, *_OPTIONAL_FIELDS))
_REVIEW_STATES = {"owner_review_approved": "approved", "owner_review_rejected": "rejected"}


def review_claim_schema() -> dict[str, Any]:
    """Return the model-facing schema for a review claim submitted with propose_memory."""
    item = model_consolidation_schema()["properties"]["claim_proposals"]["items"]
    properties = {name: deepcopy(item["properties"][name]) for name in (*_CLAIM_FIELDS, *_OPTIONAL_FIELDS)}
    properties["kind"]["enum"] = [kind for kind in properties["kind"]["enum"] if kind in STATED_VALUE_KINDS]
    for name in _OPTIONAL_FIELDS:
        properties[name]["default"] = None
    return {
        "type": "object",
        "description": (
            "Structured claim to hold for owner review instead of recording an assistant candidate. "
            "content must be the exact, unique, non-empty occurrence of the user's words in the latest "
            "user message. Available only when owner review is enabled for the current scope."
        ),
        "properties": properties,
        "required": list(_CLAIM_FIELDS),
        "additionalProperties": False,
    }


def _proposal(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or not set(value) <= _ALLOWED_FIELDS:
        raise ContractError("INPUT_INVALID", "review_claim")
    if not set(_CLAIM_FIELDS) <= set(value):
        raise ContractError("INPUT_INVALID", "review_claim")
    if type(value["kind"]) is not str or value["kind"] not in STATED_VALUE_KINDS:
        raise ContractError("INPUT_INVALID", "kind")
    return {"valid_from": None, "valid_to": None, **deepcopy(value)}


def _value_in_quote(proposal: dict[str, Any], quote: str) -> bool:
    """Whether the selected quote alone carries the proposal's value."""
    value = proposal["value_text"]
    if not nfkc_letters_and_digits(value):
        return value in quote
    return proposal_value_in_evidence(proposal, (quote,), require_full_value=True)


def _require_readable_text(proposal: dict[str, Any]) -> None:
    """Reject review fields whose text is empty or only whitespace."""
    texts = [proposal["subject"], proposal["predicate"], proposal["value_text"], *proposal["conditions"]]
    if any(not text.strip() for text in texts):
        raise ContractError("INPUT_INVALID", "review_claim")


def _quote_span(proof, source, content: str) -> dict[str, Any]:
    if type(content) is not str or not content or not content.strip():
        raise ContractError("INPUT_INVALID", "content")
    text = source.event["content"]
    start = text.find(content)
    if start < 0 or text.find(content, start + 1) >= 0:
        raise ContractError("DERIVATION_INVALID", "evidence_quote")
    return {
        "source_ref": proof.source_ref,
        "source_revision": proof.source_revision,
        "quote": content,
        "start": start,
        "end": start + len(content),
    }


def _review_state(reason: str) -> str:
    if reason == PENDING:
        return "pending"
    state = _REVIEW_STATES.get(reason)
    if state is None:
        raise ContractError("STORAGE_UNAVAILABLE", "review_state")
    return state


def submit_review_claim(core, context, claim, content, *, scope_id):
    """Submit one structured claim through the reviewed owner-publication path."""
    proof = context.request_message
    if proof is None or proof.scope_id != scope_id or scope_id not in context.allowed_scope_ids:
        raise ContractError("ACCESS_DENIED", "request_message_binding")
    now = utc_timestamp(core.clock.utc_now())
    with core.storage.write(context, remaining_seconds=1.0) as tx:
        tx.claims.require_request_message()
        if refusal := capture_refusal(tx, context):
            raise ContractError("ACCESS_DENIED", refusal)
        mode, _marker = private.recall_state(tx, context, now)
        if mode is not None:
            raise ContractError("ACCESS_DENIED", "private_mode")
        if not policy(tx, scope_id)["enabled"]:
            raise ContractError("ACCESS_DENIED", "owner_review")
        if proof.source_ref in blocked_refs(tx, "event", (proof.source_ref,)):
            raise ContractError("ACCESS_DENIED", "held_evidence")
        source = tx.source(proof.source_ref, proof.source_revision)
        if source is None:
            raise ContractError("SOURCE_MISSING")
        if source.scope_id != scope_id:
            raise ContractError("ACCESS_DENIED", "evidence_scope")
        proposal = _proposal(claim)
        proposal["evidence_spans"] = [_quote_span(proof, source, content)]
        result = {
            "protocol_version": "1.1",
            "source_refs": [f"{proof.source_ref}@{proof.source_revision}"],
            "claim_proposals": [proposal],
            "resume_proposals": [],
            "reference_proposals": [],
        }
        validated = validate_claims(tx, result, scope_id)
        _require_readable_text(proposal)
        if not _value_in_quote(proposal, content):
            raise ContractError("DERIVATION_INVALID", "evidence_value")
        mutation = apply_claim(
            tx,
            validated["claim_proposals"][0],
            scope_id,
            now,
            allowed_kinds=latest_instruction_kinds(tx, scope_id),
        )
        version = tx.claims.version(mutation.ref, mutation.revision)
        if version is None:
            raise ContractError("STORAGE_UNAVAILABLE", "review_state")
        if not proof.live():
            raise ContractError("ACCESS_DENIED", "request_message_binding")
        return {"authority": "owner_review_only", "review_state": _review_state(version.reason)}
