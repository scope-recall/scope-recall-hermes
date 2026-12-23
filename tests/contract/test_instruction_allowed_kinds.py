"""Owner-selected extraction kinds for one scope instruction, without keyword guessing."""

from __future__ import annotations

import itertools
import json
import sqlite3
from dataclasses import replace

import pytest
from scope_recall.contracts import ContractError
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.evidence_support import using_support
from scope_recall.core.management import MemoryManagement
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.semantic_proposals import prepare_publication
from scope_recall.maintenance import memory
from v11_support import context, source_event

from tests.contract.test_candidate_lifecycle import Evaluator, _candidate, _finish_source_work
from tests.contract.test_claims import accept, app, capture, draft
from tests.contract.test_normalized_evidence import envelope
from tests.contract.test_worker import (
    Clock as WorkerClock,
)
from tests.contract.test_worker import (
    FakeConsolidation,
    _mark_embed_done,
    consolidation_payload,
    worker_app,
)


def _owner(core, ctx):
    return MemoryManagement(core, InstallationMaintenance(ctx))


def _actions(core):
    with sqlite3.connect(core.storage.path) as conn:
        return conn.execute("SELECT action_id,action FROM management_actions").fetchall()


def _details(core):
    with sqlite3.connect(core.storage.path) as conn:
        return conn.execute("SELECT stage,error_code,error_field FROM work_error_details").fetchall()


def test_instruction_kinds_are_versioned_preserved_and_cleared(app):
    core, ctx = app
    owner = _owner(core, ctx)
    old_keys = {"scope_id", "version", "text", "changed_at", "changed_by"}
    first = owner.set_memory_instruction("TEST-scope", "只记事实")
    assert set(first) == old_keys
    assert _actions(core) == []

    second = owner.set_memory_instruction("TEST-scope", "只记事实和决定", allowed_kinds=["fact", "decision"])
    assert second["allowed_kinds"] == ["fact", "decision"]
    assert owner.memory_instructions("TEST-scope")[0]["allowed_kinds"] == ["fact", "decision"]

    third = owner.set_memory_instruction("TEST-scope", "只改文本")
    assert third["allowed_kinds"] == ["fact", "decision"]
    assert owner.memory_instructions("TEST-scope")[0]["allowed_kinds"] == ["fact", "decision"]

    cleared = owner.set_memory_instruction("TEST-scope", "清除限制", allowed_kinds=None)
    assert set(cleared) == old_keys
    history = owner.memory_instructions("TEST-scope")
    assert [row["version"] for row in history] == [4, 3, 2, 1]
    assert set(history[0]) == old_keys
    assert set(history[3]) == old_keys
    assert [row.get("allowed_kinds") for row in history] == [None, ["fact", "decision"], ["fact", "decision"], None]
    assert len(_actions(core)) == 2


def test_instruction_kinds_validation_rejects_empty_unknown_duplicate_and_wrong_type(app):
    core, ctx = app
    owner = _owner(core, ctx)
    owner.set_memory_instruction("TEST-scope", "原规则", allowed_kinds=["fact"])
    actions_before = _actions(core)
    for value in ([], "fact", ["fact", "fact"], ["fact", "observation"], ["fact", 1]):
        with pytest.raises(ContractError) as raised:
            owner.set_memory_instruction("TEST-scope", "坏规则", allowed_kinds=value)
        assert (raised.value.code, raised.value.field) == ("INPUT_INVALID", "allowed_kinds")
    with pytest.raises(ContractError) as raised:
        owner.set_memory_instruction("TEST-scope", "坏规则", clear_allowed_kinds=1)
    assert (raised.value.code, raised.value.field) == ("INPUT_INVALID", "clear_allowed_kinds")
    history = owner.memory_instructions("TEST-scope")
    assert [(row["version"], row["text"]) for row in history] == [(1, "原规则")]
    assert _actions(core) == actions_before


def test_instruction_kinds_old_records_stay_readable_without_row(app):
    core, ctx = app
    with sqlite3.connect(core.storage.path) as conn:
        conn.execute(
            "INSERT INTO scope_memory_instructions VALUES(?,?,?,?,?)",
            ("TEST-scope", 1, "老指令", "2026-09-01T00:00:00Z", "local_user_management"),
        )
        conn.commit()
    assert _owner(core, ctx).memory_instructions("TEST-scope") == [
        {
            "scope_id": "TEST-scope",
            "version": 1,
            "text": "老指令",
            "changed_at": "2026-09-01T00:00:00Z",
            "changed_by": "local_user_management",
        }
    ]
    assert _actions(core) == []


def test_instruction_cli_options_are_exclusive_and_preserve_when_omitted(app):
    core, ctx = app
    owner = _owner(core, ctx)
    parser = memory.parser()
    args = parser.parse_args(
        ["instruction-set", "--scope", "TEST-scope", "--text", "ON", "--allowed-kinds", "fact", "decision"]
    )
    assert memory.execute(owner, args)["allowed_kinds"] == ["fact", "decision"]
    args = parser.parse_args(["instruction-set", "--scope", "TEST-scope", "--text", "TEXT"])
    assert memory.execute(owner, args)["allowed_kinds"] == ["fact", "decision"]
    args = parser.parse_args(["instruction-set", "--scope", "TEST-scope", "--text", "CLEAR", "--clear-allowed-kinds"])
    cleared = memory.execute(owner, args)
    assert set(cleared) == {"scope_id", "version", "text", "changed_at", "changed_by"}
    with pytest.raises(ContractError) as raised:
        memory.execute(
            owner,
            parser.parse_args(
                ["instruction-set", "--scope", "TEST-scope", "--text", "BAD", "--allowed-kinds", "fact", "fact"]
            ),
        )
    assert (raised.value.code, raised.value.field) == ("INPUT_INVALID", "allowed_kinds")
    assert len(owner.memory_instructions("TEST-scope")) == 3
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "instruction-set",
                "--scope",
                "TEST-scope",
                "--text",
                "BOTH",
                "--allowed-kinds",
                "fact",
                "--clear-allowed-kinds",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "instruction-set",
                "--scope",
                "TEST-scope",
                "--text",
                "REPEAT",
                "--allowed-kinds",
                "fact",
                "--allowed-kinds",
                "decision",
            ]
        )


def _two_claims(source):
    return [
        draft(source, "蓝色", kind="fact", predicate="配色", statement_kind="assertion"),
        draft(source, "蓝色", kind="decision", predicate="决定"),
    ]


def test_worker_sibling_keeps_kept_item_and_reports_policy_rejection(worker_app):
    core, ctx, _clock = worker_app
    _owner(core, ctx).set_memory_instruction("TEST-scope", "只记事实", allowed_kinds=["fact"])
    source = capture(core, ctx, "TEST-project 配色 蓝色，决定用蓝色。")
    _mark_embed_done(core)
    model = FakeConsolidation(lambda sources, **kwargs: consolidation_payload(sources[0], claims=_two_claims(source)))
    receipt = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    with sqlite3.connect(core.storage.path) as conn:
        assert conn.execute("SELECT kind FROM claims ORDER BY kind").fetchall() == [("fact",)]
    assert ("claim", "DERIVATION_INVALID", "allowed_kinds") in _details(core)


def test_worker_all_disallowed_claims_settle_without_retry(worker_app):
    core, ctx, _clock = worker_app
    _owner(core, ctx).set_memory_instruction("TEST-scope", "只记事实", allowed_kinds=["fact"])
    source = capture(core, ctx, "TEST-project 配色 蓝色，决定用蓝色。")
    _mark_embed_done(core)
    claim = draft(source, "蓝色", kind="decision", predicate="决定")
    model = FakeConsolidation(lambda sources, **kwargs: consolidation_payload(sources[0], claims=[claim]))
    receipt = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    assert model.calls == 1
    with sqlite3.connect(core.storage.path) as conn:
        assert conn.execute("SELECT count(*) FROM claims").fetchone()[0] == 0
    assert ("claim", "DERIVATION_INVALID", "allowed_kinds") in _details(core)


@pytest.mark.parametrize(
    ("commit_kinds", "expected"),
    [(["decision"], ()), (["fact", "decision"], ("fact",))],
)
def test_concurrent_policy_change_requires_both_start_and_commit_kinds(worker_app, commit_kinds, expected):
    core, ctx, _clock = worker_app
    owner = _owner(core, ctx)
    owner.set_memory_instruction("TEST-scope", "只记事实", allowed_kinds=["fact"])
    source = capture(core, ctx, "TEST-project 配色 蓝色，决定用蓝色。")
    _mark_embed_done(core)

    class Changing(FakeConsolidation):
        def propose(self, sources, **kwargs):
            owner.set_memory_instruction("TEST-scope", "运行中更改", allowed_kinds=commit_kinds)
            return super().propose(sources, **kwargs)

    model = Changing(lambda sources, **kwargs: consolidation_payload(sources[0], claims=_two_claims(source)))
    receipt = core.drain_worker(ctx, consolidation=model, max_items=1, remaining_seconds=10)
    assert (receipt.completed, receipt.retried, receipt.failed) == (1, 0, 0)
    with sqlite3.connect(core.storage.path) as conn:
        kinds = tuple(row[0] for row in conn.execute("SELECT kind FROM claims ORDER BY kind"))
    assert kinds == expected


def test_same_slot_merge_into_another_kind_checks_the_kind_again(app):
    core, ctx = app
    owner = _owner(core, ctx)
    source = capture(core, ctx, "TEST-project 配色 蓝色。")
    existing = accept(core, ctx, draft(source, "蓝色", kind="decision", predicate="配色")).items[0]
    proposal = draft(source, "蓝色", kind="fact", predicate="配色", statement_kind="assertion")
    proposal["evidence_spans"][0].update(start=0, end=len(source.event["content"]))

    def update(messages, **kwargs):
        candidates = json.loads(messages[-1]["content"])["candidates"]
        target = next(candidate for candidate in candidates if candidate["ref"] == existing.ref)
        return json.dumps(
            dict(support="supported", action="update", target_ref=target["ref"], target_revision=target["revision"])
        )

    verdicts = prepare_publication(core.storage, ctx, envelope(proposal), (source,), update)
    owner.set_memory_instruction("TEST-scope", "只记事实", allowed_kinds=["fact"])
    with using_support(verdicts):
        receipt = core.records.accept_consolidation(
            ctx,
            consolidation_payload(source, claims=[proposal]),
            scope_id="TEST-scope",
            remaining_seconds=10,
        )
    assert receipt.items == ()
    assert len(core.claim_history(ctx, existing.ref)) == 1


def test_candidate_reevaluation_cannot_bypass_scope_kinds(app):
    core, ctx = app
    saved, _source, proposal, _registration = _candidate(core, ctx)
    _finish_source_work(core)
    _owner(core, ctx).set_memory_instruction("TEST-scope", "只记事实", allowed_kinds=["fact"])
    evaluator = Evaluator(proposal)
    core.drain_worker(ctx, consolidation=evaluator, max_items=8, remaining_seconds=10)
    assert evaluator.calls == 1
    history = core.claim_history(ctx, saved.ref)
    assert len(history) == 1
    assert history[-1].state == "proposed"


def _capture_scope(core, ctx, scope_id, text, key):
    event = source_event(
        source_event_key=key,
        source_revision=1,
        origin="human_direct",
        role="user",
        content=text,
        occurred_at="2026-09-01T12:00:00Z",
        recorded_at="2026-09-01T12:00:00Z",
        time_precision="instant",
        capture_state="complete",
        evidence_refs=[],
    )
    saved = core.record_event(ctx, event, scope_id=scope_id, remaining_seconds=10)
    assert saved.durability == "persisted"
    return core.source(ctx, saved.event_refs[0].ref, 1)


@pytest.fixture
def multi_scope_worker(tmp_path):
    original = context(tmp_path / "TEST-multi-kinds")
    binding = replace(original.binding, scope_ids=frozenset({"TEST-scope-a", "TEST-scope-b"}))
    ctx = replace(
        original,
        binding=binding,
        allowed_scope_ids=binding.scope_ids,
        project_id="TEST-project",
        branch_id="TEST-main",
    )
    core = MemoryCore(CoreConfig(binding), clock=WorkerClock())
    core.initialize()
    core.test_sequence = itertools.count(1)
    return core, ctx, core.clock


def test_scope_policy_only_applies_to_its_own_scope(multi_scope_worker):
    core, ctx, _clock = multi_scope_worker
    owner = _owner(core, ctx)
    owner.set_memory_instruction("TEST-scope-a", "只记事实", allowed_kinds=["fact"])
    owner.set_memory_instruction("TEST-scope-b", "只记决定", allowed_kinds=["decision"])
    _capture_scope(core, ctx, "TEST-scope-a", "TEST-project 配色 蓝色，决定用蓝色。", "TEST-kinds/a")
    _capture_scope(core, ctx, "TEST-scope-b", "TEST-project 配色 蓝色。", "TEST-kinds/b")
    _mark_embed_done(core)

    def build(sources):
        source = sources[0]
        if source.scope_id == "TEST-scope-a":
            claims = _two_claims(source)
        else:
            claims = [draft(source, "蓝色", kind="fact", predicate="配色", statement_kind="assertion")]
        return consolidation_payload(source, claims=claims)

    model = FakeConsolidation(lambda sources, **kwargs: build(sources))
    for _ in range(3):
        core.drain_worker(ctx, consolidation=model, max_items=4, remaining_seconds=20)
    with sqlite3.connect(core.storage.path) as conn:
        rows = conn.execute("SELECT kind,scope_id FROM claims").fetchall()
    assert rows == [("fact", "TEST-scope-a")]
    assert sum(1 for detail in _details(core) if detail[2] == "allowed_kinds") == 2


def test_long_instruction_omission_still_restricts_every_page_schema(worker_app):
    core, ctx, _clock = worker_app
    long_text = "长" * 2000
    _owner(core, ctx).set_memory_instruction("TEST-scope", long_text, allowed_kinds=["fact"])
    capture(core, ctx, "TEST 长消息：" + "我们决定把日志保留三十天，告警发到值班群。" * 300)
    _mark_embed_done(core)
    calls = []

    class Port:
        def propose(self, messages, *, remaining_seconds):
            calls.append(messages)
            return json.dumps(json.loads(messages[-1]["content"])["empty_result"])

    core.consolidation = Port()
    for _ in range(12):
        core.drain_worker(ctx, max_items=4, remaining_seconds=20)
    assert len(calls) > 1
    for messages in calls:
        assert long_text not in "\n".join(message["content"] for message in messages)
        schema, _ = json.JSONDecoder().raw_decode(messages[0]["content"].split("Schema: ", 1)[1])
        assert schema["properties"]["claim_proposals"]["items"]["properties"]["kind"]["enum"] == ["fact"]
