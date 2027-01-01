"""Synthetic retained rollouts joined through real hooks and MCP dispatch."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
from scope_recall.adapters.clients.mcp_server import build_server
from scope_recall.contracts import ContractError
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.management import MemoryManagement
from scope_recall.core.restore import InstallationMaintenance

from tests.host.test_local_account_pin import shared_world
from tests.host.test_mutation_authorization import mutation
from tests.v11_support import source_event


def user_row(text, turn, *, message="TEST-message", sequence=1, order=0):
    """Create the retained user shape observed in the native contract."""
    return dict(
        timestamp="2026-11-16T00:00:01Z",
        type="response_item",
        payload=dict(
            type="message",
            id=message,
            role="user",
            content=[dict(type="input_text", text=text)],
            internal_chat_message_metadata_passthrough=dict(
                turn_id=turn,
                content_item_kinds=["user.text"],
                content_item_metadata=[dict(provenance=dict(type="user"))],
            ),
        ),
        metadata=dict(
            history_sequence=sequence,
            sampled_through_sequence=0,
            retained_source=dict(
                id=dict(message_id=message, turn_id=turn, role="user"),
                revision="TEST-retained-" + message,
                complete=True,
            ),
            client_authored=False,
            user_input_order=order,
            mcp_attribution=dict(status="none"),
        ),
    )


@pytest.fixture
def native_codex(tmp_path):
    """Use a pinned shared entry without any live host, models or credentials."""
    shared_world(tmp_path)
    config = load_shared_client(tmp_path / "first", "codex")
    core = MemoryCore(CoreConfig(config.to_binding()))
    session, turn = str(uuid4()), str(uuid4())
    audience = resolve_runtime_audience(config, str(config.home))
    context = trusted_context(
        config, audience, session_id=session, actor_origin="human_direct", mutation=True, project_root=str(config.home)
    )
    with core.storage.write(context) as tx:
        tx.registry.register_entry(config.entry_id, config.entry_name, "codex", now=core.clock.utc_now())
    server = build_server(config, workspace=config.home, core=core)
    hook = CodexHookHandler(config, core=core)
    scope = audience.capture_scope_id

    def capture(key, text, actor=context):
        event = source_event(source_event_key=key, content=text, occurred_at=None, time_precision="unknown")
        return core.record_event(actor, event, scope_id=scope).event_refs[0]

    world = SimpleNamespace(core=core, context=context, scope=scope, capture=capture)
    claim, body = mutation(world, "revise")
    record = config.home / "sessions" / "TEST-rollout.jsonl"
    record.parent.mkdir(parents=True)
    rows = [dict(type="session_meta", payload=dict(id=session, cwd=str(config.home)))]

    def write():
        record.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def event(name, **fields):
        return hook.handle_payload(
            dict(
                hook_event_name=name,
                session_id=session,
                turn_id=turn,
                cwd=str(config.home),
                transcript_path=str(record),
                **fields,
            )
        )

    def prepare(text="Please correct TEST-project 配色: 银色。", *, tool="revise", payload=None, order=0):
        rows[:] = rows[:1] + [user_row(text, turn, order=order)]
        write()
        event("PreModelRequest")
        rows.append(
            dict(
                timestamp="2026-11-16T00:00:02Z",
                type="response_item",
                payload=dict(
                    type="custom_tool_call",
                    id="TEST-item",
                    name="exec",
                    namespace="functions",
                    internal_chat_message_metadata_passthrough=dict(turn_id=turn),
                ),
                metadata=dict(history_sequence=2, sampled_through_sequence=1, client_authored=False),
            )
        )
        write()
        if tool == "revise":
            from scope_recall.adapters.clients.boundary import host_source_key

            key = host_source_key(
                host="codex",
                installation_id=config.installation_id,
                session_id=session,
                event_kind="user",
                event_id=turn,
            )
            with core.storage.read(context) as tx:
                source = tx.sources.source_by_event_key(key)
            assert source is not None, hook.diagnostics
            body["source_evidence_refs"] = [f"{source.ref}@{source.revision}"]
        used = body if payload is None else payload
        event("PreToolUse", tool_use_id="TEST-call", tool_name="mcp__scope-recall__" + tool, tool_input=used)
        return used

    meta = dict(
        threadId=session,
        sessionId=session,
        windowId=session + ":0",
        callId="TEST-call",
        itemId="TEST-item",
        **{"x-codex-turn-metadata": dict(session_id=session, thread_id=session, turn_id=turn)},
    )

    def call(tool, payload, metadata=meta):
        return getattr(server, tool)(SimpleNamespace(request_context=SimpleNamespace(meta=metadata)), **payload)

    yield SimpleNamespace(
        **vars(world),
        config=config,
        server=server,
        hook=hook,
        session=session,
        turn=turn,
        claim=claim,
        body=body,
        rows=rows,
        record=record,
        write=write,
        event=event,
        prepare=prepare,
        meta=meta,
        call=call,
    )
    hook.close()


def test_codex_stdio_native_witness_allows_suppression(native_codex):
    """The actual MCP transport consumes hook evidence and commits a legal suppression."""
    w = native_codex
    body = dict(protocol_version="1.1", target_refs=[w.claim.ref], mode="suppress", expected_revisions={w.claim.ref: 1})
    w.prepare(f"Suppress {w.claim.ref}.", tool="forget", payload=body)

    async def run():
        env = dict(os.environ)
        repo = Path(__file__).parents[3]
        env["PYTHONPATH"] = os.pathsep.join(part for part in (str(repo), env.get("PYTHONPATH", "")) if part)
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "scope_recall.adapters.codex.mcp_entry", "--home", str(w.config.home), "--host", "codex"],
            env=env,
            cwd=str(w.config.home),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("forget", body, meta=w.meta)
                assert not result.is_error, result
                replay = await session.call_tool("forget", body, meta=w.meta)
                assert replay.is_error

    asyncio.run(run())
    with w.core.storage.read(w.context) as tx:
        assert tx.claims.versions(w.claim.ref)[-1].suppressed


def test_codex_public_revision_uses_native_source(native_codex):
    w = native_codex
    w.prepare()
    result = w.call("revise", w.body)
    assert result["result"]["items"][0]["revision"] == 2
    assert w.core.current_claim(w.context, w.claim.ref).payload["value_text"] == "银色"


def test_codex_revision_receipt_requires_a_new_tool_witness(native_codex):
    """The same user and request ID survive a fresh native tool call ID."""
    w = native_codex
    w.body["request_id"] = "TEST-durable-revise"
    w.prepare()
    first = w.call("revise", w.body)
    assert first["result"]["items"][0]["revision"] == 2
    epoch = w.core.status(w.context).memory_epoch
    with pytest.raises(ContractError):
        w.call("revise", w.body)
    row = json.loads(json.dumps(w.rows[-1]))
    row["payload"]["id"] = "TEST-new-item"
    row["metadata"]["history_sequence"] = 3
    w.rows.append(row)
    w.write()
    w.event("PreToolUse", tool_use_id="TEST-new-call", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    meta = dict(w.meta, callId="TEST-new-call", itemId="TEST-new-item")
    result = w.call("revise", w.body, meta)
    assert result["result"] == first["result"]
    assert w.core.status(w.context).memory_epoch == epoch
    assert w.core.current_claim(w.context, w.claim.ref).revision == 2


def test_codex_proposal_links_user_without_promoting_authority(native_codex):
    w = native_codex
    body = dict(protocol_version="1.1", content="TEST-proposed 配色 金色。")
    w.prepare("TEST user message", tool="propose_memory", payload=body)
    result = w.call("propose_memory", body)["result"]
    assert result["authority"] == "assistant_visible_only"
    ref = result["receipt"]["event_refs"][0]
    source = w.core.source(w.context, ref["ref"], ref["revision"])
    assert source.event["origin"] == "assistant_visible" and source.event["role"] == "assistant"
    assert len(source.event["evidence_refs"]) == 1
    linked, revision = source.event["evidence_refs"][0].rsplit("@", 1)
    assert w.core.source(w.context, linked, int(revision)).event["content"] == "TEST user message"
    proposal = dict(
        kind="fact",
        subject="TEST-proposed",
        predicate="配色",
        value_text="金色",
        conditions=[],
        statement_kind="assertion",
        valid_from=None,
        valid_to=None,
        evidence_spans=[dict(source_ref=source.ref, source_revision=source.revision, quote=body["content"])],
    )
    try:
        accepted = w.core.records.accept_claim_proposals(
            w.context,
            dict(
                protocol_version="1.1",
                source_refs=[f"{source.ref}@{source.revision}"],
                claim_proposals=[proposal],
                resume_proposals=[],
                reference_proposals=[],
            ),
            scope_id=w.scope,
        )
    except ContractError:
        pass
    else:
        assert all(item.state != "active" for item in accepted.items)


@pytest.mark.parametrize(
    "missing", ["pretool", "watermark", "new_request", "new_prompt", "new_user", "other_item", "bad_refs"]
)
def test_codex_nearby_invalid_witnesses_refuse(native_codex, missing):
    w = native_codex
    w.prepare()
    if missing == "pretool":
        w.meta["callId"] = "TEST-manual-rpc"
    elif missing == "watermark":
        w.rows[-1]["metadata"].pop("sampled_through_sequence")
        w.write()
    elif missing == "new_request":
        w.event("PreModelRequest")
    elif missing == "new_prompt":
        w.event("UserPromptSubmit", prompt="Keep the original record.")
    elif missing == "new_user":
        w.rows.append(user_row("Keep the original record.", w.turn, message="TEST-steer", sequence=3, order=1))
        w.write()
    elif missing == "other_item":
        w.meta["itemId"] = "TEST-other-item"
    else:
        w.body["source_evidence_refs"] = ["event-broken@not-a-revision"]
    with pytest.raises(ContractError):
        w.call("revise", w.body)
    assert w.core.current_claim(w.context, w.claim.ref).revision == 1


def test_codex_first_user_order_need_not_restart_at_zero(native_codex):
    w = native_codex
    w.prepare(order=7)
    assert w.call("revise", w.body)["result"]["items"][0]["revision"] == 2


def test_codex_identical_text_has_distinct_native_sources(native_codex):
    w = native_codex
    w.prepare()
    original = w.body["source_evidence_refs"][0]
    w.rows.append(
        user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-second", sequence=3, order=1)
    )
    w.write()
    w.event("PreModelRequest")
    from scope_recall.adapters.clients.boundary import host_source_key

    key = host_source_key(
        host="codex",
        installation_id=w.config.installation_id,
        session_id=w.session,
        event_kind="record",
        event_id="TEST-second",
    )
    with w.core.storage.read(w.context) as tx:
        source = tx.sources.source_by_event_key(key)
    assert source is not None
    w.body["source_evidence_refs"] = [f"{source.ref}@{source.revision}"]
    assert w.body["source_evidence_refs"][0] != original
    parent = dict(
        w.rows[2],
        payload=dict(w.rows[2]["payload"], id="TEST-new-item"),
        metadata=dict(history_sequence=4, sampled_through_sequence=3, client_authored=False),
    )
    w.rows.append(parent)
    w.write()
    w.event("PreToolUse", tool_use_id="TEST-new-call", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    meta = dict(w.meta, callId="TEST-new-call", itemId="TEST-new-item")
    assert w.call("revise", w.body, meta)["result"]["items"][0]["revision"] == 2


def test_codex_deleted_opener_is_not_reimported_for_binding(native_codex):
    w = native_codex
    w.prepare()
    ref = w.body["source_evidence_refs"][0].rsplit("@", 1)[0]
    w.capture("TEST-delete-command", f"Delete {ref}.")
    w.core.forget(
        w.context, dict(protocol_version="1.1", target_refs=[ref], mode="delete", expected_revisions={ref: 1})
    )
    w.event("PreModelRequest")
    w.event("PreToolUse", tool_use_id="TEST-new-call", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    with pytest.raises(ContractError):
        w.call("revise", w.body, dict(w.meta, callId="TEST-new-call"))
    assert w.core.current_claim(w.context, w.claim.ref).revision == 1


REVIEW_TEXT = "TEST-atlas finish copper."
REVIEW_CLAIM = dict(
    kind="decision",
    subject="TEST-atlas",
    predicate="finish",
    value_text="copper",
    statement_kind="decision",
    conditions=[],
)


def _review_counts(w):
    with w.core.storage.read(w.context) as tx:
        return {
            name: tx._check().execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for name in ("source_events", "claims", "work_items")
        }


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_codex_review_claim_publishes_only_through_owner_review(native_codex, decision):
    w = native_codex
    owner = MemoryManagement(w.core, InstallationMaintenance(w.context))
    owner.set_review_policy(w.scope, True, expected_version=0)
    body = dict(protocol_version="1.1", content=REVIEW_TEXT, review_claim=dict(REVIEW_CLAIM))
    w.prepare(REVIEW_TEXT, tool="propose_memory", payload=body)
    sources_before = _review_counts(w)["source_events"]
    result = w.call("propose_memory", body)["result"]
    assert result["authority"] == "owner_review_only"
    assert result["review_state"] == "pending"
    assert _review_counts(w)["source_events"] == sources_before
    items = owner.reviews(source="fact")["items"]
    assert len(items) == 1
    item = items[0]
    assert item["content"] == "copper"
    ref = item["key"][1]
    assert w.core.current_claim(w.context, ref) is None
    owner.review_decide(item["key"], decision, expected_version=item["version"])
    assert owner.reviews(source="fact")["items"] == []
    if decision == "approve":
        current = w.core.current_claim(w.context, ref)
        assert current is not None
        assert current.payload["value_text"] == "copper"
        assert current.state == "active"
    else:
        assert w.core.current_claim(w.context, ref) is None
        rejected = w.core.claim_history(w.context, ref)[-1]
        assert rejected.state == "proposed"
        assert rejected.reason == "owner_review_rejected"


def test_codex_review_claim_accepts_chinese_fragment_quote(native_codex):
    w = native_codex
    owner = MemoryManagement(w.core, InstallationMaintenance(w.context))
    owner.set_review_policy(w.scope, True, expected_version=0)
    text = "请先确认 TEST-atlas 的配色改为琥珀色，再保存。"
    quote = "TEST-atlas 的配色改为琥珀色"
    body = dict(
        protocol_version="1.1",
        content=quote,
        review_claim=dict(REVIEW_CLAIM, predicate="配色", value_text="琥珀色"),
    )
    w.prepare(text, tool="propose_memory", payload=body)
    result = w.call("propose_memory", body)["result"]
    assert result["authority"] == "owner_review_only"
    assert result["review_state"] == "pending"
    items = owner.reviews(source="fact")["items"]
    assert len(items) == 1
    item = items[0]
    assert item["content"] == "琥珀色"
    span = item["evidence"][0]
    assert span["quote"] == quote
    assert span["start"] == text.index(quote)
    assert span["end"] == span["start"] + len(quote)
    assert w.core.source(w.context, span["source_ref"], span["source_revision"]).event["content"] == text
    assert w.core.current_claim(w.context, item["key"][1]) is None


@pytest.mark.parametrize("field", ["subject", "predicate", "value_text", "condition"])
def test_codex_review_claim_refuses_blank_text(native_codex, field):
    w = native_codex
    owner = MemoryManagement(w.core, InstallationMaintenance(w.context))
    owner.set_review_policy(w.scope, True, expected_version=0)
    claim = dict(REVIEW_CLAIM)
    if field == "condition":
        claim["conditions"] = [" "]
    else:
        claim[field] = " "
    body = dict(protocol_version="1.1", content=REVIEW_TEXT, review_claim=claim)
    w.prepare(REVIEW_TEXT, tool="propose_memory", payload=body)
    before = _review_counts(w)
    with pytest.raises(ContractError):
        w.call("propose_memory", body)
    assert _review_counts(w) == before
    assert owner.reviews(source="fact")["items"] == []


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "empty",
        "mismatch",
        "ambiguous",
        "forged_source",
        "mixed_refs",
        "allowed_kinds",
        "tampered",
        "unsupported_value",
        "value_outside_quote",
    ],
)
def test_codex_review_claim_refusals_leave_no_pending_review_or_source(native_codex, case):
    w = native_codex
    owner = MemoryManagement(w.core, InstallationMaintenance(w.context))
    if case != "disabled":
        owner.set_review_policy(w.scope, True, expected_version=0)
    text = REVIEW_TEXT
    body = dict(protocol_version="1.1", content=REVIEW_TEXT, review_claim=dict(REVIEW_CLAIM))
    if case == "empty":
        body["content"] = ""
    elif case == "mismatch":
        text = "TEST-atlas finish silver."
        body["content"] = "TEST-atlas finish copper."
    elif case == "ambiguous":
        text = REVIEW_TEXT + " " + REVIEW_TEXT
    elif case == "forged_source":
        source = w.capture("TEST-forged-source", "TEST-atlas finish copper.")
        body["review_claim"].update(source_ref=source.ref, source_revision=1)
    elif case == "mixed_refs":
        source = w.capture("TEST-mixed-reference", "TEST unrelated reference.")
        body["evidence_refs"] = [f"{source.ref}@1"]
    elif case == "allowed_kinds":
        owner.set_memory_instruction(w.scope, "只记事实", allowed_kinds=["fact"])
    elif case == "unsupported_value":
        body["review_claim"]["value_text"] = "platinum"
    elif case == "value_outside_quote":
        text = "TEST-atlas finish copper. TEST-atlas finish platinum."
        body["content"] = "TEST-atlas finish copper."
        body["review_claim"]["value_text"] = "platinum"
    w.prepare(text, tool="propose_memory", payload=body)
    call_body = body
    if case == "tampered":
        call_body = dict(body, review_claim=dict(body["review_claim"], value_text="silver"))
    before = _review_counts(w)
    pending = owner.reviews(source="fact")["items"]
    refusals = {
        "disabled": ("ACCESS_DENIED", "owner_review"),
        "unsupported_value": ("DERIVATION_INVALID", "evidence_value"),
        "value_outside_quote": ("DERIVATION_INVALID", "evidence_value"),
        "tampered": ("ACCESS_DENIED", "request_message_binding"),
    }
    with pytest.raises(ContractError) as error:
        w.call("propose_memory", call_body)
    if case in refusals:
        assert (error.value.code, error.value.field) == refusals[case]
    assert _review_counts(w) == before
    assert owner.reviews(source="fact")["items"] == pending
    assert pending == []


def test_codex_native_binding_supports_omitted_mcp_attribution_and_refuses_non_none(native_codex):
    """Codex 0.178+ omits mcp_attribution while attesting retained user provenance; non-none values stay refused."""
    w = native_codex
    row = user_row("Please correct TEST-project 配色: 银色。", w.turn, order=0)
    del row["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + [row]
    w.write()
    w.event("PreModelRequest")
    w.rows.append(
        dict(
            timestamp="2026-11-16T00:00:02Z",
            type="response_item",
            payload=dict(
                type="custom_tool_call",
                id="TEST-item",
                name="exec",
                namespace="functions",
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=2, sampled_through_sequence=1, client_authored=False),
        )
    )
    w.write()
    from scope_recall.adapters.clients.boundary import host_source_key

    key = host_source_key(
        host="codex", installation_id=w.config.installation_id, session_id=w.session, event_kind="user", event_id=w.turn
    )
    with w.core.storage.read(w.context) as tx:
        source = tx.sources.source_by_event_key(key)
    assert source is not None
    w.body["source_evidence_refs"] = [f"{source.ref}@{source.revision}"]
    w.event("PreToolUse", tool_use_id="TEST-call", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    assert w.call("revise", w.body)["result"]["items"][0]["revision"] == 2

    # Non-{"status": "none"} mcp_attribution, missing provenance, or incomplete retained_source must refuse.
    from scope_recall.adapters.clients.native_binding import _latest

    for bad_case in ("complete_mcp_attr", "null_mcp_attr", "incomplete_retained", "no_provenance", "client_authored"):
        bad = user_row("Please correct TEST-project 配色: 金色。", w.turn, message="TEST-bad", sequence=1, order=0)
        if bad_case == "complete_mcp_attr":
            bad["metadata"]["mcp_attribution"] = dict(status="complete", sources=[dict(server_name="x", tool_name="y")])
        elif bad_case == "null_mcp_attr":
            bad["metadata"]["mcp_attribution"] = None
        elif bad_case == "incomplete_retained":
            del bad["metadata"]["mcp_attribution"]
            bad["metadata"]["retained_source"]["complete"] = False
        elif bad_case == "no_provenance":
            del bad["metadata"]["mcp_attribution"]
            bad["payload"]["internal_chat_message_metadata_passthrough"]["content_item_metadata"] = [
                dict(provenance=dict(type="harness"))
            ]
        else:
            del bad["metadata"]["mcp_attribution"]
            bad["metadata"]["client_authored"] = True
        with pytest.raises(ContractError) as exc:
            _latest([bad])
        assert (exc.value.code, exc.value.field) == ("ACCESS_DENIED", "request_message_binding")


def test_codex_native_binding_supports_large_rollout_and_steer_without_stealing_opener(native_codex, monkeypatch):
    """Bounded tail reads allow mutations on >READ_BYTES rollouts while keeping opener vs steer distinct."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.boundary import host_source_key

    w = native_codex
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    # Part 1: >READ_BYTES padding before sequence=1 opener (turn provably starts inside tail).
    padding = [dict(type="ignored", payload="x" * 2048) for _ in range(10)]
    turn_ctx = dict(timestamp="2026-11-16T00:00:00Z", type="turn_context", payload=dict(cwd=str(w.config.home)))
    opener = user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-m1", sequence=1, order=0)
    del opener["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + padding + [turn_ctx, opener]
    w.write()
    assert w.record.stat().st_size > transcript.READ_BYTES
    w.event("PreModelRequest")
    w.rows.append(
        dict(
            timestamp="2026-11-16T00:00:02Z",
            type="response_item",
            payload=dict(
                type="custom_tool_call",
                id="TEST-item",
                name="exec",
                namespace="functions",
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=2, sampled_through_sequence=1, client_authored=False),
        )
    )
    w.write()
    opener_key = host_source_key(
        host="codex", installation_id=w.config.installation_id, session_id=w.session, event_kind="user", event_id=w.turn
    )
    with w.core.storage.read(w.context) as tx:
        src1 = tx.sources.source_by_event_key(opener_key)
    assert src1 is not None
    w.body["source_evidence_refs"] = [f"{src1.ref}@{src1.revision}"]
    w.event("PreToolUse", tool_use_id="TEST-call", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    assert w.call("revise", w.body)["result"]["items"][0]["revision"] == 2

    # Part 2: Append >READ_BYTES padding + identical-text steer inside the SAME turn.
    # Cursor already holds opener="TEST-m1", so steer binds to record:TEST-m2, never stealing user:<turn>.
    steer = user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-m2", sequence=3, order=1)
    del steer["metadata"]["mcp_attribution"]
    w.rows.extend(padding)
    w.rows.append(steer)
    w.write()
    w.event("PreModelRequest")
    w.rows.append(
        dict(
            timestamp="2026-11-16T00:00:04Z",
            type="response_item",
            payload=dict(
                type="custom_tool_call",
                id="TEST-item-2",
                name="exec",
                namespace="functions",
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=4, sampled_through_sequence=3, client_authored=False),
        )
    )
    w.write()
    steer_key = host_source_key(
        host="codex",
        installation_id=w.config.installation_id,
        session_id=w.session,
        event_kind="record",
        event_id="TEST-m2",
    )
    with w.core.storage.read(w.context) as tx:
        src2 = tx.sources.source_by_event_key(steer_key)
    assert src2 is not None and src2.ref != src1.ref
    prop_body = dict(protocol_version="1.1", content="TEST-steer proposal")
    w.event(
        "PreToolUse",
        tool_use_id="TEST-call-2",
        tool_name="mcp__scope-recall__propose_memory",
        tool_input=prop_body,
    )
    meta2 = dict(w.meta, callId="TEST-call-2", itemId="TEST-item-2")
    prop_res = w.call("propose_memory", prop_body, meta2)["result"]
    assert prop_res["candidate"] is True
    prop_ref = prop_res["receipt"]["event_refs"][0]
    stored_prop = w.core.source(w.context, prop_ref["ref"], prop_ref["revision"])
    assert f"{src2.ref}@{src2.revision}" in stored_prop.event["evidence_refs"]


def test_codex_native_binding_fails_closed_when_truncated_turn_opener_is_unknown(native_codex, monkeypatch):
    """If a single turn spans >READ_BYTES without a self-anchored opener in witness state, refuse rather than guess."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.native_binding import _path, _turn_complete_in_window

    w = native_codex
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    padding = [dict(type="ignored", payload="x" * 2048) for _ in range(10)]
    steer = user_row("Remember TEST-blind steer.", w.turn, message="TEST-m2", sequence=5, order=1)
    del steer["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + padding + [steer]
    w.write()
    w.event("PreModelRequest")
    w.rows.append(
        dict(
            timestamp="2026-11-16T00:00:02Z",
            type="response_item",
            payload=dict(
                type="custom_tool_call",
                id="TEST-item",
                name="exec",
                namespace="functions",
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=6, sampled_through_sequence=5, client_authored=False),
        )
    )
    w.write()
    body = dict(protocol_version="1.1", content="TEST-blind proposal")
    w.event("PreToolUse", tool_use_id="TEST-call", tool_name="mcp__scope-recall__propose_memory", tool_input=body)
    with pytest.raises(ContractError) as exc:
        w.call("propose_memory", body)
    assert (exc.value.code, exc.value.field) == ("ACCESS_DENIED", "request_message_binding")
    state = json.loads(_path(w.config, w.session).read_text(encoding="utf-8"))
    assert state.get("last_refusal") == "truncated_turn_opener_unknown"

    # Interleaved foreign turn after current turn already started, or compaction before seq=1, must NOT claim complete.
    first_same = user_row("TEST same turn", w.turn, message="m1", sequence=2, order=0)
    interleaved = user_row("TEST other turn", "other-turn", message="m2", sequence=3, order=0)
    later_same = user_row("TEST steer", w.turn, message="m3", sequence=4, order=1)
    assert _turn_complete_in_window([first_same, interleaved, later_same], w.turn, 4) is False
    compaction = dict(type="response_item", payload=dict(type="compaction"))
    restarted = user_row("TEST post-compact", w.turn, message="m4", sequence=1, order=1)
    assert _turn_complete_in_window([compaction, restarted], w.turn, 1) is False


def test_codex_native_binding_separate_home_sessions_root_and_doctor_diagnostics(tmp_path):
    """Separate client home refuses until --sessions-root is declared, and doctor reports non-sensitive diagnostics."""
    from scope_recall.adapters.clients.native_binding import _path, _rows
    from scope_recall.adapters.installation import HermesIdentityError
    from scope_recall.maintenance import shared
    from scope_recall.maintenance.doctor import run_doctor
    from scope_recall.maintenance.shared_run import SharedStoreError

    root, home, host_home = tmp_path / "store", tmp_path / "entry", tmp_path / "host"
    sessions = host_home / "sessions"
    shared.init_shared(root=root, agent_id="test")
    shared.attach(root=root, instance_root=home, host="codex", entry_id="codex", display_name="Test")
    cfg = load_shared_client(home, "codex")
    session, turn = str(uuid4()), str(uuid4())
    record = sessions / "2026/10/01/rollout-sep.jsonl"
    record.parent.mkdir(parents=True)
    rows = [
        dict(type="session_meta", payload=dict(id=session, source="cli", cwd=str(tmp_path))),
        user_row("Remember TEST separate home.", turn, message="m1", sequence=1, order=0),
    ]
    del rows[1]["metadata"]["mcp_attribution"]
    record.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # Undeclared separate home refuses and preserves symbolic refusal even after Stop resets the turn generation.
    with pytest.raises(ContractError) as exc:
        _rows(cfg, str(record), session)
    assert (exc.value.code, exc.value.field) == ("ACCESS_DENIED", "request_message_binding")
    hook = CodexHookHandler(cfg)
    try:
        hook.handle_payload(
            dict(
                hook_event_name="PreModelRequest",
                session_id=session,
                turn_id=turn,
                cwd=str(tmp_path),
                transcript_path=str(record),
            )
        )
        hook.handle_payload(
            dict(
                hook_event_name="Stop",
                session_id=session,
                turn_id=turn,
                cwd=str(tmp_path),
                transcript_path=str(record),
                last_assistant_message="done",
            ),
            local_record=False,
        )
    finally:
        hook.close()
    refusal = json.loads(_path(cfg, session).read_text(encoding="utf-8")).get("last_refusal")
    assert refusal == "sessions_outside_trusted_root"
    doc_before = run_doctor(host="codex", instance_root=home)
    checks_before = {c["name"]: c for c in doc_before.checks}
    assert checks_before["codex_sessions_root"]["result"] == "missing"
    assert checks_before["codex_native_binding"]["result"] == "refused"
    assert "sessions_outside_trusted_root=1" in checks_before["codex_native_binding"]["detail"]

    # Reject unsafe sessions_root targets (inside store, parent containing store, own scope-recall, non-codex host).
    for bad_root in (root / "sessions", tmp_path, home / "scope-recall"):
        with pytest.raises((SharedStoreError, HermesIdentityError)):
            shared.configure_sessions_root(instance_root=home, sessions_root=bad_root)

    # Declare trusted sessions_root: binding succeeds, reverse-overlap attach is refused, and doctor reports configured.
    updated = shared.configure_sessions_root(instance_root=home, sessions_root=sessions)
    assert updated["sessions_root"] == str(sessions.resolve())
    with pytest.raises((SharedStoreError, HermesIdentityError)):
        shared.attach(
            root=root,
            instance_root=sessions / "nested-entry",
            host="claude-code",
            entry_id="claude",
            display_name="Claude",
            grants_like=("codex",),
            capture_like="codex",
        )
    cfg2 = load_shared_client(home, "codex")
    loaded_rows, _size = _rows(cfg2, str(record), session)
    assert len(loaded_rows) == 2
    # A rollout outside the declared sessions_root still refuses.
    outside = tmp_path / "other" / "rollout-outside.jsonl"
    outside.parent.mkdir(parents=True)
    outside.write_text(record.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ContractError) as exc2:
        _rows(cfg2, str(outside), session)
    assert (exc2.value.code, exc2.value.field) == ("ACCESS_DENIED", "request_message_binding")
    doc_after = run_doctor(host="codex", instance_root=home)
    checks_after = {c["name"]: c for c in doc_after.checks}
    assert checks_after["codex_sessions_root"]["result"] == "ok"
    assert checks_after["codex_sessions_root"]["detail"] == "configured"

    # Clearing sessions_root returns cleanly to default <home>/sessions.
    cleared = shared.configure_sessions_root(instance_root=home, sessions_root=None)
    assert cleared["sessions_root"] is None
    assert load_shared_client(home, "codex").sessions_root is None


def test_codex_native_binding_tolerates_compaction_marker_without_metadata(native_codex):
    """Codex compaction response items without metadata do not break binding, while malformed user rows still refuse."""
    from scope_recall.adapters.clients.native_binding import _latest, _rows

    w = native_codex
    compaction = dict(
        timestamp="2026-11-16T00:00:00Z",
        type="response_item",
        payload=dict(type="compaction", encrypted_content="x"),
    )
    opener = user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-m1", sequence=1, order=0)
    del opener["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + [compaction, opener]
    w.write()
    rows, _size = _rows(w.config, str(w.record), w.session)
    assert _latest(rows)[0] == "TEST-m1"

    # A user response_item missing metadata must still refuse.
    bad_user = dict(timestamp="2026-11-16T00:00:01Z", type="response_item", payload=opener["payload"])
    w.rows[:] = w.rows[:1] + [bad_user]
    w.write()
    with pytest.raises(ContractError) as exc:
        _rows(w.config, str(w.record), w.session)
    assert (exc.value.code, exc.value.field) == ("ACCESS_DENIED", "request_message_binding")


def test_codex_native_binding_captures_cold_cursor_steer_beyond_multiple_pages(native_codex, monkeypatch):
    """PreModelRequest binds a mid-turn steer past 3+ READ_BYTES pages without scanning history or moving Cursor."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.boundary import host_source_key

    w = native_codex
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    filler = [
        dict(
            timestamp="2026-10-01T00:00:00Z",
            type="response_item",
            payload=dict(
                type="message",
                role="assistant",
                id=f"TEST-fill-{i}",
                content=[dict(type="output_text", text=f"filler-{i}-" + ("x" * 2048))],
                internal_chat_message_metadata_passthrough=dict(turn_id="TEST-old-turn"),
            ),
            metadata=dict(history_sequence=i + 1, client_authored=False),
        )
        for i in range(14)
    ]
    opener = user_row("Please inspect TEST-project 配色.", w.turn, message="TEST-m1", sequence=15, order=0)
    steer = user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-m2", sequence=16, order=1)
    del opener["metadata"]["mcp_attribution"]
    del steer["metadata"]["mcp_attribution"]
    turn_ctx = dict(timestamp="2026-10-01T00:00:01Z", type="turn_context", payload=dict(cwd=str(w.config.home)))
    w.rows[:] = w.rows[:1] + filler + [turn_ctx, opener, steer]
    w.write()
    assert w.record.stat().st_size > 3 * transcript.READ_BYTES
    cursor = transcript.Cursor(w.config.home, w.session, w.record)
    cursor.path.unlink(missing_ok=True)
    w.event("PreModelRequest")
    # Cursor stays untouched (cold), while the steer itself is captured under record:TEST-m2 and binds cleanly.
    assert not cursor.path.exists()
    key = host_source_key(
        host="codex",
        installation_id=w.config.installation_id,
        session_id=w.session,
        event_kind="record",
        event_id="TEST-m2",
    )
    with w.core.storage.read(w.context) as tx:
        src = tx.sources.source_by_event_key(key)
    assert src is not None
    w.body["source_evidence_refs"] = [f"{src.ref}@{src.revision}"]
    w.rows.append(
        dict(
            timestamp="2026-10-01T00:00:02Z",
            type="response_item",
            payload=dict(
                type="custom_tool_call",
                id=w.meta["itemId"],
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=17, sampled_through_sequence=16, client_authored=False),
        )
    )
    w.write()
    w.event("PreToolUse", tool_use_id=w.meta["callId"], tool_name="mcp__scope-recall__revise", tool_input=w.body)
    assert w.call("revise", w.body)["result"]["items"][0]["revision"] == 2


def test_codex_sessions_root_rejects_ancestor_link_unc_and_cross_entry_overlap(tmp_path):
    """sessions_root refuses ancestor links before resolve, UNC paths without probing, and cross-entry overlaps."""
    from scope_recall.adapters.audiences import HermesIdentityError
    from scope_recall.maintenance import shared

    root, home_a, home_b = tmp_path / "store", tmp_path / "entry-a", tmp_path / "entry-b"
    real_base = tmp_path / "real-base"
    real_sessions = real_base / "sessions"
    real_sessions.mkdir(parents=True)
    shared.init_shared(root=root, agent_id="test")
    shared.attach(root=root, instance_root=home_a, host="codex", entry_id="codex-a", display_name="A")
    shared.attach(
        root=root,
        instance_root=home_b,
        host="codex",
        entry_id="codex-b",
        display_name="B",
        grants_like=("codex-a",),
        capture_like="codex-a",
    )

    # Relative and UNC paths are rejected syntactically before filesystem probing.
    for bad in (Path("relative/sessions"), Path(r"\\192.0.2.1\share\sessions")):
        with pytest.raises((shared.SharedStoreError, HermesIdentityError)):
            shared.configure_sessions_root(instance_root=home_a, sessions_root=bad)

    # Ancestor symlink/junction is refused before .resolve() strips it.
    link_parent = tmp_path / "link-parent"
    try:
        link_parent.symlink_to(real_base, target_is_directory=True)
    except OSError:
        link_parent = None
    if link_parent is not None:
        for linked_target in (link_parent / "sessions", link_parent / "new-sessions"):
            with pytest.raises((shared.SharedStoreError, HermesIdentityError)):
                shared.configure_sessions_root(instance_root=home_a, sessions_root=linked_target)

    # Cross-entry sessions_root overlap (same, child, parent) is refused.
    shared.configure_sessions_root(instance_root=home_a, sessions_root=real_sessions)
    for overlapping in (real_sessions, real_sessions / "2026", real_base):
        with pytest.raises((shared.SharedStoreError, HermesIdentityError)):
            shared.configure_sessions_root(instance_root=home_b, sessions_root=overlapping)


def test_codex_growth_from_small_to_truncated_preserves_anchor_and_clears_null_cwd(native_codex, monkeypatch):
    """Rollout growing from <4 KiB to >READ_BYTES keeps opener/cwd anchor; explicit null cwd never falls back."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.native_binding import _path, request_context
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    w = native_codex
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    # 1. Start with a <4 KiB rollout and run PreModelRequest so opener_head_len < 4096 is anchored.
    opener = user_row("Please inspect TEST-project 配色.", w.turn, message="TEST-m1", sequence=1, order=0)
    del opener["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + [opener]
    w.write()
    assert w.record.stat().st_size < 4096
    w.event("PreModelRequest")
    saved = json.loads(_path(w.config, w.session).read_text(encoding="utf-8"))
    assert 0 < saved["opener_head_len"] < 4096 and saved["turn_openers"][w.turn] == "TEST-m1"

    # 2. Grow the SAME turn past READ_BYTES so opener rolls out of the tail, then append steer.
    filler = [
        dict(
            timestamp="2026-10-01T00:00:01Z",
            type="response_item",
            payload=dict(
                type="message",
                role="assistant",
                id=f"TEST-grow-{i}",
                content=[dict(type="output_text", text=f"grow-{i}-" + ("x" * 2048))],
                internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
            ),
            metadata=dict(history_sequence=i + 2, client_authored=False),
        )
        for i in range(6)
    ]
    steer = user_row("Please correct TEST-project 配色: 银色。", w.turn, message="TEST-m2", sequence=8, order=1)
    del steer["metadata"]["mcp_attribution"]
    parent = dict(
        timestamp="2026-10-01T00:00:02Z",
        type="response_item",
        payload=dict(
            type="custom_tool_call",
            id=w.meta["itemId"],
            internal_chat_message_metadata_passthrough=dict(turn_id=w.turn),
        ),
        metadata=dict(history_sequence=9, sampled_through_sequence=8, client_authored=False),
    )
    w.rows[:] = w.rows[:1] + [opener] + filler + [steer, parent]
    w.write()
    assert w.record.stat().st_size > transcript.READ_BYTES
    w.event("PreModelRequest")
    w.event("PreToolUse", tool_use_id=w.meta["callId"], tool_name="mcp__scope-recall__revise", tool_input=w.body)
    from scope_recall.adapters.clients.boundary import host_source_key

    steer_key = host_source_key(
        host="codex",
        installation_id=w.config.installation_id,
        session_id=w.session,
        event_kind="record",
        event_id="TEST-m2",
    )
    with w.core.storage.read(w.context) as tx:
        steer_src = tx.sources.source_by_event_key(steer_key)
    assert steer_src is not None
    w.body["source_evidence_refs"] = [f"{steer_src.ref}@{steer_src.revision}"]
    w.event("PreToolUse", tool_use_id="TEST-call-grow", tool_name="mcp__scope-recall__revise", tool_input=w.body)
    # 3. Verify request_context does NOT hold the witness lock across yield so Interrupt revokes live() immediately.
    mcp_ctx = SimpleNamespace(request_context=SimpleNamespace(meta=dict(w.meta, callId="TEST-call-grow")))
    with request_context(w.server, mcp_ctx, "revise", w.body, w.context) as bound:
        assert bound.request_message is not None and bound.request_message.live() is True
        w.event("Interrupt")
        assert bound.request_message.live() is False

    # 4. Explicit turn_context cwd=None clears session_meta cwd and respects PRIVATE_MODE_UNVERIFIED.
    secret_dir = w.config.home / "secret-dir"
    secret_dir.mkdir(exist_ok=True)
    MemoryManagement(w.core, InstallationMaintenance(w.context)).private_on(
        target="project", project=str(secret_dir), mode="full"
    )
    null_ctx = dict(timestamp="2026-10-01T00:00:03Z", type="turn_context", payload=dict(cwd=None))
    steer3 = user_row("TEST private unverified steer", w.turn, message="TEST-m3", sequence=10, order=2)
    del steer3["metadata"]["mcp_attribution"]
    w.rows[:] = w.rows[:1] + [opener, null_ctx, steer3]
    w.write()
    w.event("PreModelRequest")
    key3 = host_source_key(
        host="codex",
        installation_id=w.config.installation_id,
        session_id=w.session,
        event_kind="record",
        event_id="TEST-m3",
    )
    with w.core.storage.read(w.context) as tx:
        assert tx.sources.source_by_event_key(key3) is None
