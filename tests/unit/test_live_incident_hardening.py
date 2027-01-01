"""Regression tests for live-production incident root causes and horizontal sibling fixes."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from scope_recall.adapters.clients import (
    hook_entry,
    mcp_server,
    prompt_recall,
    remote_client,
    remote_server,
)
from scope_recall.adapters.hermes import prefetch as hermes_prefetch
from scope_recall.adapters.hermes import remote_handler, tool_surface
from scope_recall.contracts import ContractError, InstanceBinding, TrustedContext
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.candidate_lifecycle import RULE_VERSION
from scope_recall.core.claims import Qualification
from scope_recall.core.deadline import RequestDeadline, using_request_deadline
from scope_recall.maintenance import cli as maintenance_cli
from scope_recall.runtime import codex_cli, vector_retention, vector_upkeep, worker_entry
from scope_recall.runtime.models import AuxiliaryModelError
from scope_recall.vector import cache as vector_cache
from scope_recall.vector import imports as vector_imports
from scope_recall.vector import sqlite_store

from tests.v11_support import source_event


def _run_coro_no_sockets(coro):
    """Drive an async coroutine without creating a Windows ProactorEventLoop socketpair (v11_guard T0 safe)."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError("coroutine yielded unexpectedly")


async def _inline_threadpool(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _binding(tmp_path: Path) -> InstanceBinding:
    data = tmp_path / "data"
    data.mkdir(parents=True, exist_ok=True)
    return InstanceBinding(
        agent_id="TEST-agent",
        installation_id="TEST-install",
        data_directory=data,
        scope_ids=frozenset({"TEST-scope"}),
        test_mode=True,
    )


def _ctx(binding: InstanceBinding, *, session_id: str = "TEST-session") -> TrustedContext:
    return TrustedContext(
        binding,
        session_id,
        binding.scope_ids,
        "human_direct",
        project_id="TEST-project",
        branch_id="TEST-branch",
    )


@contextmanager
def _open_core(root: Path, *, session_id: str = "TEST-session"):
    binding = _binding(root)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    try:
        yield core, _ctx(binding, session_id=session_id), binding
    finally:
        core.recall_diagnostics.close()


def _seed_candidate(
    core: MemoryCore,
    ctx: TrustedContext,
    predicate: str,
    s1: tuple[str, int, str],
    lifecycle: dict[str, object],
    *,
    evidence: tuple[tuple[str, int, str], ...] = (),
    clear_existing_evidence: bool = False,
) -> str:
    s1_ref, s1_rev, quote = s1
    proposal = {
        "kind": "preference",
        "subject": "Alice",
        "predicate": predicate,
        "value_text": f"coffee-{predicate}",
        "conditions": [],
        "statement_kind": "preference",
        "valid_from": "2026-01-01T00:00:00Z",
        "valid_to": None,
        "evidence_spans": [{"source_ref": s1_ref, "source_revision": s1_rev, "quote": quote}],
    }
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            proposal,
            Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
            recorded_at="2026-01-01T00:00:00Z",
        )
        tx.candidates.register(saved.ref, saved.revision, observed_at="2026-01-01T00:00:00Z")
        cid = saved.ref
        conn = tx._check(write=True)
        conn.execute("DELETE FROM candidate_evaluations WHERE candidate_ref=?", (cid,))
        conn.execute(
            "DELETE FROM work_items WHERE work_type='evaluate_candidate' AND subject_ref=?",
            (f"candidate:{cid}",),
        )
        if clear_existing_evidence:
            conn.execute("DELETE FROM candidate_evidence WHERE candidate_ref=?", (cid,))
        conn.execute(
            """UPDATE candidate_lifecycle
               SET processing_state=?,reason=?,rule_version=?,
                   last_evidence_at=?,last_evaluated_at=?,created_at=?,updated_at=?
               WHERE candidate_ref=? AND candidate_revision=1""",
            (
                lifecycle.get("state", "waiting_evidence"),
                lifecycle["reason"],
                lifecycle.get("rule_ver", RULE_VERSION),
                lifecycle["last_ev"],
                lifecycle["last_eval"],
                "2026-01-01T00:00:00Z",
                lifecycle["updated"],
                cid,
            ),
        )
        for ref, rev, obs in evidence:
            conn.execute(
                """INSERT OR IGNORE INTO candidate_evidence(
                       candidate_ref,candidate_revision,source_ref,source_revision,observed_at)
                   VALUES (?,1,?,?,?)""",
                (cid, ref, rev, obs),
            )
    return cid


def test_mapped_index_verify_timeout_preserves_cache_and_checkpoint(tmp_path: Path) -> None:
    """A deadline TimeoutError during checksum verification must never invalidate the cache."""
    db_path = tmp_path / "vectors.sqlite3"
    store = sqlite_store.SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    store.open()
    try:
        store.upsert_records(
            [
                {
                    "id": f"p10:ev-{i}@1:sp",
                    "scope_id": f"s{i}",
                    "source": "source_event",
                    "target": f"ev-{i}@1",
                    "updated_at": "2026-12-30T00:00:00Z",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                }
                for i in range(4)
            ]
        )
        receipt = store.maintain_index(max_rows=512)
        assert receipt["outcome"] in {"indexed", "built", "ready"}
        conn = store._require_conn()
        gen = store._get_meta_text("cache_generation")
        assert gen
        # Force verification to run again under an exhausted RequestDeadline (exact live production trigger!).
        store._set_meta("cache_verify_after", "0")
        store._set_meta("cache_verify_page", "0")
        conn.commit()
        state = vector_cache._state(conn, store.dimensions)
        assert state is not None
        expired = RequestDeadline.from_absolute(0.0, clock=lambda: 10.0)
        with using_request_deadline(expired):
            verified, reason = store._mapped._verify(conn, state)
        assert reason is None
        assert verified == 0
        # Generation stays intact, no .invalid marker created, verify_after remains "0" to resume next pass.
        assert store._get_meta_text("cache_generation") == gen
        assert store._get_meta_text("cache_verify_after") == "0"
        assert not (store._mapped.root / f"{gen}.invalid").exists()
        # Partial progress before TimeoutError advances cache_verify_page and still preserves generation.
        calls = [0]
        orig_digest = store._mapped._page_digest

        def _fail_second(st, key, first, count):
            calls[0] += 1
            if calls[0] == 2:
                raise TimeoutError("mid-verify budget")
            return orig_digest(st, key, first, count)

        store._mapped._page_digest = _fail_second  # type: ignore[method-assign]
        try:
            verified2, reason2 = store._mapped._verify(conn, state)
        finally:
            store._mapped._page_digest = orig_digest  # type: ignore[method-assign]
        assert reason2 is None
        assert verified2 == 1
        assert int(store._get_meta_text("cache_verify_page") or "0") >= 1
        assert store._get_meta_text("cache_verify_after") == "0"
        assert not (store._mapped.root / f"{gen}.invalid").exists()
    finally:
        store.close()


def test_mapped_scope_and_index_close_isolates_per_array_errors(tmp_path: Path) -> None:
    """One failing memmap close must not leak the remaining Windows mmap handles."""
    closed: list[str] = []

    class _FakeMmap:
        def __init__(self, label: str, *, fail: bool = False) -> None:
            self.label = label
            self.fail = fail

        def close(self) -> None:
            closed.append(self.label)
            if self.fail:
                raise BufferError("exported pointers exist")

    scope = object.__new__(vector_cache.MappedScope)
    scope.arrays = {
        "raw.f32": SimpleNamespace(_mmap=_FakeMmap("raw", fail=True)),
        "norms.f64": SimpleNamespace(_mmap=_FakeMmap("norms")),
        "seqs.i64": SimpleNamespace(_mmap=_FakeMmap("seqs", fail=True)),
        "prefix.f32": SimpleNamespace(_mmap=_FakeMmap("coarse")),
    }
    scope.raw = scope.arrays["raw.f32"]
    scope.norms = scope.arrays["norms.f64"]
    scope.seqs = scope.arrays["seqs.i64"]
    scope.coarse = scope.arrays["prefix.f32"]
    scope.close()
    assert closed == ["raw", "norms", "seqs", "coarse"]
    assert scope.arrays == {}
    assert scope.raw is None and scope.norms is None and scope.seqs is None and scope.coarse is None

    closed_scopes: list[str] = []

    class _FakeScope:
        def __init__(self, label: str, *, fail: bool = False) -> None:
            self.label = label
            self.fail = fail

        def close(self) -> None:
            closed_scopes.append(self.label)
            if self.fail:
                raise OSError("handle busy")

    index = vector_cache.MappedIndex(tmp_path / "v.sqlite3", 4)
    index.generation = "gen-1"
    index.scopes = {"a": _FakeScope("a", fail=True), "b": _FakeScope("b")}  # type: ignore[assignment]
    index.close()
    assert closed_scopes == ["a", "b"]
    assert index.scopes == {}
    assert index.generation == ""


def test_sqlite_vector_store_reaper_reaps_standalone_and_survives_faults(tmp_path: Path) -> None:
    """Standalone stores register for stale-mmap reaping and one failing store cannot abort the sweep."""
    db_path = tmp_path / "standalone.sqlite3"
    store = sqlite_store.SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    store.open()
    try:
        assert store in sqlite_store._LIVE_STORES
        calls: list[str] = []

        class _BoomStore:
            def release_stale_mappings(self) -> bool:
                calls.append("boom")
                raise RuntimeError("transient fault")

        boom = _BoomStore()
        original_release = store.release_stale_mappings
        store.release_stale_mappings = lambda: calls.append("good") or True  # type: ignore[method-assign]
        with sqlite_store._SHARED_RO_LOCK:
            sqlite_store._LIVE_STORES.add(boom)  # type: ignore[arg-type]
        try:
            released = sqlite_store.release_stale_readonly_mappings()
            assert released >= 1
            assert "boom" in calls and "good" in calls
        finally:
            store.release_stale_mappings = original_release  # type: ignore[method-assign]
            with sqlite_store._SHARED_RO_LOCK:
                sqlite_store._LIVE_STORES.discard(boom)  # type: ignore[arg-type]
    finally:
        store.close()
    assert store not in sqlite_store._LIVE_STORES


def test_vector_import_page_deadline_yields_without_unreadable_poison(tmp_path: Path, monkeypatch) -> None:
    """An exhausted deadline during legacy import must yield cleanly rather than poisoning unreadable cooldown."""
    db_path = tmp_path / "vectors.sqlite3"
    store = sqlite_store.SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    store.open()
    try:
        conn = store._require_conn()
        legacy_path = tmp_path / "legacy.sqlite3"
        source_key = f"sqlite:{legacy_path}"
        conn.execute(
            "INSERT INTO vector_imports(source,watermark,state,retry_after) VALUES (?,0,'copy',0)",
            (source_key,),
        )
        conn.commit()
        monkeypatch.setattr(vector_imports, "_sqlite_page", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError()))
        expired = RequestDeadline.from_absolute(0.0, clock=lambda: 10.0)
        with using_request_deadline(expired):
            result = vector_imports.import_page(store, visible=lambda _row: True)
        assert result == {"outcome": "yielded", "rows": 0}
        row = conn.execute(
            "SELECT state, last_error, retry_after FROM vector_imports WHERE source=?",
            (source_key,),
        ).fetchone()
        assert row is not None
        assert row["state"] == "copy"
        assert row["last_error"] == ""
        assert float(row["retry_after"] or 0) == 0.0

        # Also test real _sqlite_page SQLITE_INTERRUPT conversion (not monkeypatched TimeoutError).
        monkeypatch.undo()
        legacy_store = sqlite_store.SQLiteVectorStore(legacy_path, table_name="vectors", dimensions=4)
        legacy_store.open()
        try:
            legacy_store.upsert_records(
                [
                    {
                        "id": f"p10:leg-{i}@1:sp",
                        "scope_id": "s1",
                        "source": "source_event",
                        "target": f"leg-{i}@1",
                        "updated_at": "2026-12-30T00:00:00Z",
                        "vector": [1.0, 0.0, 0.0, 0.0],
                    }
                    for i in range(4)
                ]
            )
        finally:
            legacy_store.close()
        ticks = [0]

        def _expire_after_open() -> float:
            ticks[0] += 1
            return 0.0 if ticks[0] <= 2 else 10.0

        with using_request_deadline(RequestDeadline.from_absolute(1.0, clock=_expire_after_open)):
            # Verify _sqlite_page translates sqlite3.OperationalError('interrupted') into TimeoutError -> yielded.
            orig_connect = vector_imports.connect_readonly_sqlite

            class _InterruptConn:
                def __init__(self, inner) -> None:
                    self._inner = inner

                def set_progress_handler(self, *_a, **_k) -> None:
                    pass

                def execute(self, sql: str, params=()):
                    if "FROM vector_records" in sql:
                        raise sqlite3.OperationalError("interrupted")
                    return self._inner.execute(sql, params)

                def close(self) -> None:
                    self._inner.close()

            monkeypatch.setattr(
                vector_imports, "connect_readonly_sqlite", lambda *a, **k: _InterruptConn(orig_connect(*a, **k))
            )
            result2 = vector_imports.import_page(store, visible=lambda _row: True)
        assert result2 == {"outcome": "yielded", "rows": 0}
        row2 = conn.execute(
            "SELECT state, last_error, retry_after FROM vector_imports WHERE source=?",
            (source_key,),
        ).fetchone()
        assert row2 is not None and row2["last_error"] == "" and float(row2["retry_after"] or 0) == 0.0
    finally:
        store.close()


def test_next_vector_wake_respects_retry_at_for_collect_pending(tmp_path: Path) -> None:
    """When cache_collect_pending=1 and retry_after is in the future, vector_collect must not tight-spin at 60s."""
    now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=UTC)
    retry_at = now + timedelta(minutes=25)
    vector_dir = tmp_path / "vectors"
    vector_dir.mkdir()
    db_path = vector_dir / "vectors.sqlite3"
    store = sqlite_store.SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    store.open()
    try:
        store.upsert_records(
            [
                {
                    "id": "p10:ev-1@1:sp",
                    "scope_id": "s1",
                    "source": "source_event",
                    "target": "ev-1@1",
                    "updated_at": "2026-12-30T00:00:00Z",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        )
        assert store.maintain_index(max_rows=512)["outcome"] in {"indexed", "built", "ready"}
        store._set_meta("cache_collect_pending", "1")
        store._set_meta("cache_collect_after", "0")
        store._set_meta("cache_verify_after", str(int((now + timedelta(days=7)).timestamp())))
        store._require_conn().commit()
    finally:
        store.close()
    vector_upkeep.write_state(
        vector_dir,
        {
            "outcome": "held",
            "retry_after": retry_at.timestamp(),
        },
    )
    cfg = SimpleNamespace(
        vector=SimpleNamespace(storage_dir=str(vector_dir), tool_output_retention_days=0),
    )
    wake = vector_upkeep.next_vector_wake(cfg, now=now)
    assert wake is not None
    wake_at, reason = wake
    assert reason == "vector_collect"
    assert wake_at >= retry_at

    # Also verify vector_integrity respects retry_at when cache_verify_after=0 and collect is done.
    store2 = sqlite_store.SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    store2.open()
    try:
        store2._set_meta("cache_collect_pending", "0")
        store2._set_meta("cache_verify_after", "0")
        store2._require_conn().commit()
    finally:
        store2.close()
    wake2 = vector_upkeep.next_vector_wake(cfg, now=now)
    assert wake2 is not None
    wake_at2, reason2 = wake2
    assert reason2 == "vector_integrity"
    assert wake_at2 >= retry_at


def test_codex_cli_timeout_classified_as_auto_recoverable_timeout(monkeypatch) -> None:
    """A TimeoutError while running codex CLI classifies as timeout and records status='timeout' in the ledger."""
    route = SimpleNamespace(
        model="gpt-5.4-mini",
        subscription_budget=SimpleNamespace(max_request_bytes=65536),
    )
    finished: list[str] = []
    ledger = SimpleNamespace(
        reserve=lambda *_a, **_k: "req-1",
        finish=lambda _req_id, status, *_a, **_k: finished.append(status) or False,
    )
    monkeypatch.setattr(codex_cli, "_prepare_catalog", lambda *_a, **_k: Path("catalog.json"))
    monkeypatch.setattr(codex_cli, "_prepare_state", lambda *_a, **_k: None)
    monkeypatch.setattr(codex_cli, "_command", lambda *_a, **_k: ["codex"])
    monkeypatch.setattr(codex_cli, "_run", lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("busy")))
    adapter = codex_cli.CodexCliConsolidationAdapter(route, ledger=ledger)  # type: ignore[arg-type]
    with pytest.raises(AuxiliaryModelError) as exc_info:
        adapter.propose([{"role": "user", "content": "hi"}], remaining_seconds=10.0)
    assert exc_info.value.error_type == "timeout"
    assert finished == ["timeout"]


def test_upgrade_worker_and_cli_timeout_return_busy_not_degraded(tmp_path: Path, monkeypatch, capsys) -> None:
    """TimeoutError during store upgrade must return busy (exit 75 / store_busy), never degraded I/O failure."""
    cfg = SimpleNamespace(
        binding=SimpleNamespace(
            data_directory=tmp_path,
            agent_id="TEST-agent",
            installation_id="TEST-install",
            scope_ids=frozenset({"TEST-scope"}),
        ),
        owner_id="TEST-owner",
    )
    monkeypatch.setattr(worker_entry, "load_config", lambda _p: cfg)

    class _TimeoutStorage:
        def __init__(self, *_a, **_k) -> None:
            pass

        def initialize(self, **_k) -> None:
            raise TimeoutError("lock busy")

    monkeypatch.setattr(worker_entry, "SQLiteStorage", _TimeoutStorage)
    out = io.StringIO()
    rc = worker_entry.run_upgrade_worker(tmp_path / "runtime-config.json", output=out)
    assert rc == 75
    recorded = json.loads(out.getvalue())
    assert recorded["status"] == "busy"
    assert recorded["capability_gaps"] == ["worker_wait_timeout"]

    # CLI _upgrade_store maps TimeoutError -> error="store_busy" (not "snapshot_or_upgrade_io")
    import scope_recall.maintenance.doctor as maintenance_doctor

    monkeypatch.setattr(maintenance_doctor, "load_binding", lambda *_a, **_k: (cfg.binding, tmp_path))
    monkeypatch.setattr(
        maintenance_cli,
        "_wait_for_upgrade_lease",
        lambda *_a, **_k: (_ for _ in ()).throw(TimeoutError("lease timed out")),
    )
    cli_rc = maintenance_cli._upgrade_store(
        SimpleNamespace(host="codex", instance_root=str(tmp_path), wait_seconds=1.0, backup_dir=None)
    )
    assert cli_rc == 2
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["error"] == "store_busy"


def test_settled_to_schedule_skips_quiet_sync_unanswerable_but_keeps_async_and_doctor_counts(tmp_path: Path) -> None:
    """Quiet synchronous unanswerable rows are skipped by settled_to_schedule while async races & doctor stay exact."""
    with _open_core(tmp_path / "sweeps") as (core, ctx, _binding_obj):
        ev1 = core.record_event(
            ctx, source_event(source_event_key="s1", content="Alice likes tea."), scope_id="TEST-scope"
        )
        ev2 = core.record_event(
            ctx, source_event(source_event_key="s2", content="Alice likes tea again."), scope_id="TEST-scope"
        )
        s1_ref, s1_rev = ev1.event_refs[0].ref, ev1.event_refs[0].revision
        s2_ref, s2_rev = ev2.event_refs[0].ref, ev2.event_refs[0].revision

        def _create_candidate(
            predicate: str,
            *,
            state: str,
            reason: str,
            last_ev: str,
            last_eval: str | None,
            updated: str,
            rule_ver: str = RULE_VERSION,
            with_s2: bool = False,
        ) -> str:
            ev_rows = (
                ((s1_ref, s1_rev, last_ev), (s2_ref, s2_rev, last_ev)) if with_s2 else ((s1_ref, s1_rev, last_ev),)
            )
            return _seed_candidate(
                core,
                ctx,
                predicate,
                (s1_ref, s1_rev, "Alice likes tea."),
                {
                    "state": state,
                    "reason": reason,
                    "last_ev": last_ev,
                    "last_eval": last_eval,
                    "updated": updated,
                    "rule_ver": rule_ver,
                },
                evidence=ev_rows,
            )

        c_quiet_val = _create_candidate(
            "drink_quiet_val",
            state="waiting_evidence",
            reason="value_not_in_evidence",
            last_ev="2026-01-01T01:00:00Z",
            last_eval="2026-01-01T01:00:00Z",
            updated="2026-01-01T01:00:00Z",
        )
        c_quiet_rep = _create_candidate(
            "drink_quiet_rep",
            state="waiting_evidence",
            reason="repeat_without_restatement",
            last_ev="2026-01-01T01:00:00Z",
            last_eval="2026-01-01T01:00:00Z",
            updated="2026-01-01T01:00:00Z",
        )
        c_async_race = _create_candidate(
            "drink_async_race",
            state="waiting_evidence",
            reason="evaluated_waiting_evidence",
            last_ev="2026-01-01T01:00:00Z",
            last_eval="2026-01-01T02:00:00Z",
            updated="2026-01-01T02:00:00Z",
            with_s2=True,
        )
        c_old_rule = _create_candidate(
            "drink_old_rule",
            state="waiting_evidence",
            reason="value_not_in_evidence",
            last_ev="2026-01-01T01:00:00Z",
            last_eval="2026-01-01T01:00:00Z",
            updated="2026-01-01T01:00:00Z",
            rule_ver="old-rule-v0",
        )

        c_async_unanswerable = _create_candidate(
            "drink_async_settle_without_model",
            state="waiting_evidence",
            reason="repeat_without_restatement",
            last_ev="2026-01-01T01:30:00Z",
            last_eval="2026-01-01T02:00:00Z",
            updated="2026-01-01T02:00:00Z",
            with_s2=True,
        )
        c_suppressed_ev = _create_candidate(
            "drink_suppressed_ev",
            state="waiting_evidence",
            reason="value_not_in_evidence",
            last_ev="2026-01-01T01:00:00Z",
            last_eval="2026-01-01T01:00:00Z",
            updated="2026-01-01T01:00:00Z",
            with_s2=True,
        )

        # Record synchronous evaluations (work_id IS NULL) with matching evidence_fingerprint for quiet candidates,
        # and an async settle_without_model row (work_id NOT NULL, created_at < last_ev) for c_async_unanswerable.
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            # Suppress s2 before recording c_suppressed_ev's synchronous evaluation so its digest only reflects s1.
            conn.execute("UPDATE source_events SET suppressed=1 WHERE event_id=?", (s2_ref,))
            for cid, reason in (
                (c_quiet_val, "value_not_in_evidence"),
                (c_quiet_rep, "repeat_without_restatement"),
                (c_suppressed_ev, "value_not_in_evidence"),
            ):
                _refs, digest = tx.candidates._question(cid, 1)
                conn.execute(
                    "UPDATE candidate_lifecycle SET evidence_fingerprint=? "
                    "WHERE candidate_ref=? AND candidate_revision=1",
                    (digest, cid),
                )
                conn.execute(
                    """INSERT INTO candidate_evaluations(
                           candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,
                           rule_version,memory_epoch,state,reason,created_at,completed_at)
                       VALUES (?,1,?,'[]',?,1,'waiting_evidence',?,?,?)""",
                    (cid, digest, RULE_VERSION, reason, "2026-01-01T01:00:00Z", "2026-01-01T01:00:00Z"),
                )
            # Async settle_without_model row (work_id=999, created at 01:00 BEFORE s2 at 01:30, completed at 02:00).
            conn.execute(
                """INSERT INTO work_items(work_id,work_type,subject_ref,subject_revision,scope_id,state,available_at)
                   VALUES (999,'evaluate_candidate',?,1,'TEST-scope','done','2026-01-01T01:00:00Z')""",
                (f"candidate:{c_async_unanswerable}",),
            )
            conn.execute(
                "UPDATE candidate_lifecycle SET evidence_fingerprint='fp-s1-only' "
                "WHERE candidate_ref=? AND candidate_revision=1",
                (c_async_unanswerable,),
            )
            conn.execute(
                """INSERT INTO candidate_evaluations(
                       candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,
                       rule_version,memory_epoch,work_id,state,reason,created_at,completed_at)
                   VALUES (?,1,'fp-s1-only','[]',?,1,999,'waiting_evidence','repeat_without_restatement',?,?)""",
                (c_async_unanswerable, RULE_VERSION, "2026-01-01T01:00:00Z", "2026-01-01T02:00:00Z"),
            )

        now = "2026-01-02T00:00:00Z"
        with core.storage.read(ctx) as tx:
            due = {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
            assert c_quiet_val not in due
            assert c_quiet_rep not in due
            assert c_suppressed_ev not in due
            assert c_async_race in due
            assert c_async_unanswerable in due
            assert c_old_rule in due
            summary = tx.candidates.settling_summary(now=now)
            assert summary["settled_nothing_to_ask"] >= 3
            assert summary["settled_waiting_sweep"] == 3

        # Releasing suppression on s2 EVEN AT THE EXACT SAME TIMESTAMP as last_evaluated_at must wake c_suppressed_ev!
        from scope_recall.core import suppression

        target_s2 = SimpleNamespace(
            kind="event", ref=s2_ref, scope_id="TEST-scope", project_id="TEST-project", branch_id="TEST-branch"
        )
        with core.storage.write(ctx) as tx:
            suppression.release(tx, [target_s2], now="2026-01-01T01:00:00Z")
        with core.storage.read(ctx) as tx:
            due_after_release = {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
            assert c_suppressed_ev in due_after_release


def test_source_origin_human_direct_wakes_quiet_candidate_and_transport_rejects_null_byte(tmp_path: Path) -> None:
    """Restoring origin to human_direct wakes quiet no_authoritative_evidence; resident transport rejects NUL paths."""
    from scope_recall.adapters.clients import resident_transport
    from scope_recall.core import source_origin

    binding = _binding(tmp_path / "origin_wake")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    try:
        ev1 = core.record_event(
            ctx, source_event(source_event_key="s1", content="Alice likes tea."), scope_id="TEST-scope"
        )
        ev2 = core.record_event(
            ctx, source_event(source_event_key="s2", content="Alice likes tea again."), scope_id="TEST-scope"
        )
        s1_ref, s1_rev = ev1.event_refs[0].ref, ev1.event_refs[0].revision
        s2_ref, s2_rev = ev2.event_refs[0].ref, ev2.event_refs[0].revision
        proposal = {
            "kind": "preference",
            "subject": "Alice",
            "predicate": "drink_origin_fix",
            "value_text": "coffee-drink_origin_fix",
            "conditions": [],
            "statement_kind": "preference",
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": s1_ref, "source_revision": s1_rev, "quote": "Alice likes tea."}],
        }
        with core.storage.write(ctx) as tx:
            saved = tx.claims.append(
                "TEST-scope",
                proposal,
                Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
                recorded_at="2026-01-01T00:00:00Z",
            )
            tx.candidates.register(saved.ref, saved.revision, observed_at="2026-01-01T00:00:00Z")
            cid = saved.ref
            conn = tx._check(write=True)
            conn.execute("DELETE FROM candidate_evaluations WHERE candidate_ref=?", (cid,))
            conn.execute("UPDATE source_events SET origin='origin_unknown' WHERE event_id=?", (s2_ref,))
            conn.execute(
                """INSERT OR IGNORE INTO candidate_evidence(
                       candidate_ref,candidate_revision,source_ref,source_revision,observed_at)
                   VALUES (?,1,?,?,'2026-01-01T01:00:00Z')""",
                (cid, s2_ref, s2_rev),
            )
            _refs, digest = tx.candidates._question(cid, 1)
            conn.execute(
                """UPDATE candidate_lifecycle
                   SET processing_state='waiting_evidence',reason='no_authoritative_evidence',
                       rule_version=?,evidence_fingerprint=?,last_evidence_at='2026-01-01T01:00:00Z',
                       last_evaluated_at='2026-01-01T01:00:00Z',created_at='2026-01-01T00:00:00Z',
                       updated_at='2026-01-01T01:00:00Z'
                   WHERE candidate_ref=? AND candidate_revision=1""",
                (RULE_VERSION, digest, cid),
            )
            conn.execute(
                """INSERT INTO candidate_evaluations(
                       candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,
                       rule_version,memory_epoch,state,reason,created_at,completed_at)
                   VALUES (?,1,?,'[]',?,1,'waiting_evidence','no_authoritative_evidence',
                           '2026-01-01T01:00:00Z','2026-01-01T01:00:00Z')""",
                (cid, digest, RULE_VERSION),
            )
        now = "2026-01-02T00:00:00Z"
        with core.storage.read(ctx) as tx:
            assert cid not in {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute("UPDATE source_events SET origin='human_direct' WHERE event_id=?", (s2_ref,))
            source_origin._wake_candidates_for_human_origin(
                conn,
                {"origin": "human_direct", "sources": [{"ref": s2_ref, "revision": s2_rev}]},
                "2026-01-01T01:00:00Z",
            )
        with core.storage.read(ctx) as tx:
            assert cid in {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
        bad_body = json.dumps(
            {
                "payload": {},
                "current_refs": [],
                "gaps": [],
                "remaining": 1.0,
                "home": str(tmp_path / "bad\x00dir"),
                "host": "codex",
            }
        ).encode("utf-8")
        with pytest.raises(ValueError, match="request_route"):
            resident_transport._request(bad_body)
    finally:
        core.recall_diagnostics.close()


def test_expire_tool_vectors_two_phase_and_withheld_prefix_equivalence(tmp_path: Path) -> None:
    """Two-phase expire_tool_vectors matches exact omitted/window/repeat semantics including long-whitespace prefix."""
    binding = _binding(tmp_path / "retention")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    try:
        rows_spec = [
            ("old-win", "normal old output", "2026-01-01T00:00:00+00:00", None),
            (
                "old-omit-ws",
                (" " * 55) + "Tool execution summary (terminal): exit_code=0; output_preview=omitted",
                "2026-01-02T00:00:00+00:00",
                None,
            ),
            (
                "rec-src-only",
                "same payload",
                "2026-06-01T00:00:00+00:00",
                '{"_scope_recall_admission":{"disposition":"source_only"}}',
            ),
            ("rec-keeper", "same payload", "2026-06-02T00:00:00+00:00", None),
            ("rec-repeat", "same payload", "2026-06-03T00:00:00+00:00", None),
            ("rec-omit", "Tool execution summary (bash): output omitted", "2026-06-04T00:00:00+00:00", None),
        ]
        refs: dict[str, str] = {}
        tool_ctx = replace(ctx, actor_origin="tool_observation")
        with core.storage.write(tool_ctx) as tx:
            conn = tx._check(write=True)
            for key, content, stamp, extra in rows_spec:
                ev = source_event(
                    content=content,
                    source_event_key=key,
                    role="tool",
                    origin="tool_observation",
                    occurred_at=stamp,
                )
                written = tx.sources.put_source(ev, scope_id="TEST-scope", persisted_at=stamp)
                refs[key] = written.ref
                if extra is not None:
                    conn.execute("UPDATE source_events SET extra_json=? WHERE event_id=?", (extra, written.ref))
                conn.execute(
                    "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                    "VALUES ('embed',?,?,?,'done',?)",
                    (written.ref, 1, "TEST-scope", stamp),
                )
        deleted: list[str] = []
        # Pass 1 with limit=1 takes ONLY oldest Phase 1 row.
        c1 = vector_retention.expire_tool_vectors(
            core.storage,
            ctx,
            deleted.extend,
            embedding_space="sp",
            cutoff="2026-05-01T00:00:00+00:00",
            limit=1,
            remaining_seconds=10.0,
        )
        assert dict(c1) == {"window": 1}
        assert deleted == [f"p10:{refs['old-win']}@1:sp"]
        # Pass 2 drains remaining Phase 1 (old-omit-ws -> omitted) + Phase 2 (rec-repeat + rec-omit).
        deleted.clear()
        c2 = vector_retention.expire_tool_vectors(
            core.storage,
            ctx,
            deleted.extend,
            embedding_space="sp",
            cutoff="2026-05-01T00:00:00+00:00",
            limit=10,
            remaining_seconds=10.0,
        )
        assert dict(c2) == {"omitted": 2, "repeat": 1}
        assert deleted == [
            f"p10:{refs['old-omit-ws']}@1:sp",
            f"p10:{refs['rec-repeat']}@1:sp",
            f"p10:{refs['rec-omit']}@1:sp",
        ]
        # Pass 3 (steady state): nothing left to expire.
        deleted.clear()
        c3 = vector_retention.expire_tool_vectors(
            core.storage,
            ctx,
            deleted.extend,
            embedding_space="sp",
            cutoff="2026-05-01T00:00:00+00:00",
            limit=10,
            remaining_seconds=10.0,
        )
        assert dict(c3) == {}
        assert deleted == []
    finally:
        core.recall_diagnostics.close()


def test_remote_server_http_exception_boundaries_hook_and_private_check(tmp_path: Path, monkeypatch) -> None:
    """/hook and /private/check map SQLite/Contract/Timeout/unexpected errors cleanly with zero ASGI 500 leaks."""
    token = "test-secret-token-value"
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    cfg = remote_server.RemoteServerConfig(
        home=tmp_path,
        host="codex",
        listen="127.0.0.1",
        port=18799,
        token_sha256=token_hash,
    )
    fake_client = SimpleNamespace(entry_id="TEST-entry", audience=SimpleNamespace(capture_scope_id=None))
    monkeypatch.setattr(remote_server, "load_server_entry", lambda *_a, **_k: fake_client)

    class _FakeMCPServer:
        def streamable_http_app(self, **_kwargs):
            from starlette.applications import Starlette

            return Starlette()

    next_exc: list[Exception] = []

    def _raise_hook(*_a, **_k):
        raise next_exc[0]

    def _raise_private(*_a, **_k):
        raise next_exc[0]

    import starlette.concurrency

    monkeypatch.setattr(starlette.concurrency, "run_in_threadpool", _inline_threadpool)
    app = remote_server.build_app(
        cfg,
        hook_handler=_raise_hook,
        private_handler=_raise_private,
        tools_server=_FakeMCPServer(),
        warm=False,
    )
    routes = {route.path: route.endpoint for route in app.app.router.routes}
    hook_ep = routes["/hook"]
    priv_ep = routes["/private/check"]

    class _FakeRequest:
        def __init__(self, body_bytes: bytes, req_headers: dict[str, str]) -> None:
            self._body = body_bytes
            self.headers = req_headers

        async def body(self) -> bytes:
            return self._body

    # /private/check Content-Length pre-check -> 413
    r_413 = _run_coro_no_sockets(priv_ep(_FakeRequest(b"{}", {"content-length": "99999"})))
    assert r_413.status_code == 413

    for exc, expected_status, expected_err in [
        (sqlite3.OperationalError("disk I/O error"), 503, "store_unavailable"),
        (ContractError("DEADLINE_EXCEEDED", "storage"), 503, "store_unavailable"),
        (TimeoutError("busy"), 503, "store_unavailable"),
        (ContractError("INPUT_INVALID", "times"), 400, "invalid_request"),
        (RuntimeError("unexpected"), 500, "internal_error"),
    ]:
        next_exc[:] = [exc]
        raw = json.dumps({"session_id": "s1"}).encode("utf-8")
        resp = _run_coro_no_sockets(priv_ep(_FakeRequest(raw, {"content-length": str(len(raw))})))
        assert resp.status_code == expected_status, (exc, resp.body)
        assert json.loads(resp.body)["error"] == expected_err

    for exc, expected_status, expected_err in [
        (sqlite3.OperationalError("database is locked"), 503, "store_unavailable"),
        (ContractError("DEADLINE_EXCEEDED", "storage"), 503, "store_unavailable"),
        (TimeoutError("busy"), 503, "store_unavailable"),
        (RuntimeError("unexpected"), 500, "internal_error"),
    ]:
        next_exc[:] = [exc]
        raw = json.dumps({"payload": {"hook_event_name": "Stop"}}).encode("utf-8")
        resp = _run_coro_no_sockets(hook_ep(_FakeRequest(raw, {"content-length": str(len(raw))})))
        assert resp.status_code == expected_status, (exc, resp.body)
        assert json.loads(resp.body)["error"] == expected_err
    for resource in app._finalizers:
        resource()


def test_mcp_and_hermes_tool_boundaries_classify_timeout_and_sqlite_errors(tmp_path: Path, monkeypatch) -> None:
    """Hermes tool surface, HermesMCPServer, and Codex MCP _refusals_said classify TimeoutError & sqlite3.Error."""

    class _DummySurface(tool_surface.HermesToolSurface):
        _HANDLERS = {
            "status": lambda self, args: (_ for _ in ()).throw(self._exc),
        }

        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        @staticmethod
        def _tool_request_id_hint(_args) -> str:
            return "req-1"

    out_timeout = json.loads(_DummySurface(TimeoutError("slow")).handle_tool_call("status", {}))
    assert out_timeout["error"]["code"] == "DEADLINE_EXCEEDED"
    out_sql = json.loads(_DummySurface(sqlite3.OperationalError("locked")).handle_tool_call("status", {}))
    assert out_sql["error"]["code"] == "STORAGE_UNAVAILABLE"

    server = remote_handler.HermesMCPServer(tmp_path)
    monkeypatch.setattr(remote_handler, "checked_payload", lambda payload: payload)
    monkeypatch.setattr(remote_handler, "run_in_threadpool", _inline_threadpool)
    ctx_obj = SimpleNamespace(request_context=SimpleNamespace(meta={remote_handler.META_KEY: {"ok": True}}))
    for exc, expected_code in [
        (TimeoutError("slow"), "DEADLINE_EXCEEDED"),
        (sqlite3.OperationalError("locked"), "STORAGE_UNAVAILABLE"),
        (ContractError("STORAGE_UNAVAILABLE", "storage"), "STORAGE_UNAVAILABLE"),
    ]:
        monkeypatch.setattr(server, "_read_tool", lambda *_a, _e=exc, **_k: (_ for _ in ()).throw(_e))
        res = _run_coro_no_sockets(server.call_tool("recall", {}, context=ctx_obj))
        assert res.is_error is True
        assert json.loads(res.content[0].text)["error"] == expected_code  # type: ignore[union-attr]

    @mcp_server._refusals_said
    def _raise_timeout():
        raise TimeoutError("slow")

    @mcp_server._refusals_said
    def _raise_sql():
        raise sqlite3.OperationalError("disk I/O error")

    with pytest.raises(ToolError, match="DEADLINE_EXCEEDED"):
        _raise_timeout()
    with pytest.raises(ToolError, match="STORAGE_UNAVAILABLE"):
        _raise_sql()


def test_hook_prefetch_and_remote_client_timeout_safety(tmp_path: Path, monkeypatch, capsys) -> None:
    """Private-mode/packet timeouts map to deadline_exceeded; hook_entry catches faults; TimeoutError skips retry."""
    notes: list[str] = []
    hook = SimpleNamespace(
        core=SimpleNamespace(private_mode=lambda _ctx: (_ for _ in ()).throw(TimeoutError("busy"))),
        diagnostics=SimpleNamespace(recall_error_detail=None, recall_trace=None),
        note=lambda reason, **_k: notes.append(reason),
        session_of=lambda _p: "s1",
        remaining=lambda _d: 5.0,
    )
    pr = prompt_recall.PromptRecall(hook)  # type: ignore[arg-type]
    ctx = replace(_ctx(_binding(tmp_path)), compaction_seq=None)
    assert pr.answer({}, ctx, "hi", "req-1", (), 9999.0, ()) == {}
    assert notes[-1] == "deadline_exceeded"
    assert hook.diagnostics.recall_error_detail == "TimeoutError"

    mode, err = hermes_prefetch.Prefetch._read_private_mode(
        SimpleNamespace(private_mode=lambda _c: (_ for _ in ()).throw(TimeoutError("slow"))), ctx
    )
    assert mode is None and err == "private_mode_unavailable:DEADLINE_EXCEEDED"
    mode2, err2 = hermes_prefetch.Prefetch._read_private_mode(
        SimpleNamespace(private_mode=lambda _c: (_ for _ in ()).throw(sqlite3.OperationalError("locked"))), ctx
    )
    assert mode2 is None and err2 == "private_mode_unavailable"

    # Prefetch.recall CLI command path must NOT falsely report "none." when private_mode fails!
    import threading

    skipped: list[str] = []
    ident = SimpleNamespace(
        platform="cli",
        trusted_context=lambda **_k: ctx,
        runtime_audience=SimpleNamespace(allowed_scope_ids=ctx.allowed_scope_ids, capability_gaps=()),
        binding=ctx.binding,
    )
    adapter = SimpleNamespace(
        _lock=threading.Lock(),
        _said_lock=threading.Lock(),
        _initialized=True,
        _require_identity=lambda: ident,
        _effective_session_id=lambda _s: "TEST-session",
        _current_source_refs_overflow=False,
        _current_task_message="",
        _active_session_id="TEST-session",
        _active_turn_id="turn-1",
        _turn_counter=1,
        _brief_compactions={},
        _brief_compaction_times={},
        _brief_epoch=1,
        _current_source_refs=(),
        _private_span_receipts={},
        _diagnostics=SimpleNamespace(
            last_prefetch_skip_reason=None, capability_gaps=(), injection_tokens=0, injection_refs=()
        ),
        _require_core=lambda: SimpleNamespace(
            clock=SimpleNamespace(monotonic=lambda: 1.0),
            private_mode=lambda _c: (_ for _ in ()).throw(TimeoutError("busy")),
        ),
    )
    pf = hermes_prefetch.Prefetch(adapter)  # type: ignore[arg-type]
    monkeypatch.setattr(hermes_prefetch, "direct_owner_cli", lambda _id: True)
    monkeypatch.setattr(hermes_prefetch, "parse_recording_command", lambda _q: "pause")
    monkeypatch.setattr(pf, "_record_skip", skipped.append)
    cli_reply = pf.recall("/pause")
    assert cli_reply == "Scope Recall recording mode: unavailable."
    assert skipped == ["private_mode_unavailable:DEADLINE_EXCEEDED"]

    monkeypatch.setattr(
        hook_entry, "_handle", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("locked"))
    )
    rc = hook_entry._dispatch_and_emit(
        SimpleNamespace(diagnostics=None),  # type: ignore[arg-type]
        b"{}",
        "codex",
        None,
        empty="{}",
        recaller=None,
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "CODEX_HOOK:OperationalError" in captured.err
    assert captured.out.strip() == "{}"
    monkeypatch.setattr(hook_entry, "_handle", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        hook_entry._dispatch_and_emit(
            SimpleNamespace(diagnostics=None),  # type: ignore[arg-type]
            b"{}",
            "codex",
            None,
            empty="{}",
            recaller=None,
        )

    attempts = [0]

    class _TimeoutConn:
        sock = object()
        timeout = 1.0

        def request(self, *_a, **_k):
            attempts[0] += 1
            raise TimeoutError("timed out")

        def close(self):
            pass

    monkeypatch.setattr(remote_client, "_set_socket_timeout", lambda *_a, **_k: None)
    with pytest.raises(TimeoutError):
        remote_client._send_private_batch(_TimeoutConn(), "/private/check", b"{}", "tok", 1e12, borrowed=True)
    assert attempts[0] == 1


def test_settled_to_schedule_handles_null_last_evidence_and_quiet_model_waiting(tmp_path: Path) -> None:
    """Quiet NULL-last_evidence_at and model waiting rows skip unless newer evidence or release arrives."""
    from scope_recall.core import suppression

    with _open_core(tmp_path / "quiet_v3") as (core, ctx, _binding_obj):
        ev1 = core.record_event(
            ctx, source_event(source_event_key="s1", content="Alice drinks green tea."), scope_id="TEST-scope"
        )
        ev2 = core.record_event(
            ctx, source_event(source_event_key="s2", content="Alice drinks oolong tea."), scope_id="TEST-scope"
        )
        s1_ref, s1_rev = ev1.event_refs[0].ref, ev1.event_refs[0].revision
        s2_ref, s2_rev = ev2.event_refs[0].ref, ev2.event_refs[0].revision

        def _make(predicate: str, *, reason: str, last_ev: str | None, obs_at: str, with_s2: bool = False) -> str:
            ev_rows = ((s1_ref, s1_rev, obs_at), (s2_ref, s2_rev, obs_at)) if with_s2 else ((s1_ref, s1_rev, obs_at),)
            return _seed_candidate(
                core,
                ctx,
                predicate,
                (s1_ref, s1_rev, "Alice drinks green tea."),
                {
                    "reason": reason,
                    "last_ev": last_ev,
                    "last_eval": "2026-01-01T01:00:00Z",
                    "updated": "2026-01-01T01:00:00Z",
                },
                evidence=ev_rows,
                clear_existing_evidence=True,
            )

        c_null_quiet = _make("null_quiet", reason="value_not_in_evidence", last_ev=None, obs_at="2026-01-01T00:30:00Z")
        c_null_newer = _make(
            "null_newer", reason="value_not_in_evidence", last_ev=None, obs_at="2026-01-01T01:30:00Z", with_s2=True
        )
        c_model_quiet = _make(
            "model_quiet",
            reason="insufficient_evidence",
            last_ev="2026-01-01T01:00:00Z",
            obs_at="2026-01-01T01:00:00Z",
            with_s2=True,
        )

        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute("UPDATE source_events SET suppressed=1 WHERE event_id=?", (s2_ref,))
            for wid, cid, reason in (
                (None, c_null_quiet, "value_not_in_evidence"),
                (None, c_null_newer, "value_not_in_evidence"),
                (1001, c_model_quiet, "insufficient_evidence"),
            ):
                _refs, digest = tx.candidates._question(cid, 1)
                if wid is not None:
                    conn.execute(
                        """INSERT INTO work_items(
                               work_id,work_type,subject_ref,subject_revision,scope_id,state,available_at)
                           VALUES (?,'evaluate_candidate',?,1,'TEST-scope','done','2026-01-01T01:00:00Z')""",
                        (wid, f"candidate:{cid}"),
                    )
                conn.execute(
                    "UPDATE candidate_lifecycle SET evidence_fingerprint=? "
                    "WHERE candidate_ref=? AND candidate_revision=1",
                    (digest, cid),
                )
                conn.execute(
                    """INSERT INTO candidate_evaluations(
                           candidate_ref,candidate_revision,evidence_fingerprint,evidence_refs_json,
                           rule_version,memory_epoch,work_id,state,reason,created_at,completed_at)
                       VALUES (?,1,?,'[]',?,1,?,'waiting_evidence',?,?,?)""",
                    (cid, digest, RULE_VERSION, wid, reason, "2026-01-01T01:00:00Z", "2026-01-01T01:00:00Z"),
                )
            # Simulate s2 arriving after eval creation for c_null_newer with a different live fingerprint.
            conn.execute(
                "UPDATE candidate_evaluations SET evidence_fingerprint='fp-stale' WHERE candidate_ref=?",
                (c_null_newer,),
            )
            conn.execute(
                "UPDATE candidate_lifecycle SET evidence_fingerprint='fp-stale' WHERE candidate_ref=?",
                (c_null_newer,),
            )

        now = "2026-01-02T00:00:00Z"
        with core.storage.read(ctx) as tx:
            rows_skipped = {
                row["candidate_ref"]
                for row in tx.candidates._settling_rows(
                    skip_queued_subquery=True, skip_unanswerable_quiet=True, rule_version=RULE_VERSION
                )
            }
            assert c_null_quiet not in rows_skipped
            assert c_model_quiet not in rows_skipped
            assert c_null_newer in rows_skipped
            due = {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
            assert c_null_quiet not in due
            assert c_model_quiet not in due
            assert c_null_newer in due

        # Releasing suppression on s2 must wake model-evaluated insufficient_evidence even at the same timestamp.
        target_s2 = SimpleNamespace(
            kind="event", ref=s2_ref, scope_id="TEST-scope", project_id="TEST-project", branch_id="TEST-branch"
        )
        with core.storage.write(ctx) as tx:
            suppression.release(tx, [target_s2], now="2026-01-01T01:00:00Z")
        with core.storage.read(ctx) as tx:
            due_after = {ref for ref, _rev in tx.candidates.settled_to_schedule(now=now, limit=16)}
            assert c_model_quiet in due_after


def test_vector_retention_incremental_cursor_and_pending_clamp(tmp_path: Path, monkeypatch) -> None:
    """Phase 2 advances bounded rowid pages without livelocking, clamps at tail, and resets on database_id swap."""
    monkeypatch.setattr(vector_retention, "SCAN_PAGE_SOURCES", 2)
    monkeypatch.setattr(vector_retention, "CATCHUP_SCAN_SECONDS", 0.0)
    with _open_core(tmp_path / "ret_inc") as (core, ctx, _binding_obj):
        tool_ctx = replace(ctx, actor_origin="tool_observation")
        refs: dict[str, str] = {}
        with core.storage.write(tool_ctx) as tx:
            conn = tx._check(write=True)
            for idx, (key, content, state) in enumerate(
                (
                    ("k1", "same output", "done"),
                    ("k2", "same output", "done"),
                    ("k3", "same output", "pending"),
                    ("k4", "Tool execution summary (bash): output omitted", "done"),
                ),
                1,
            ):
                stamp = f"2026-12-30T0{idx}:00:00+00:00"
                w = tx.sources.put_source(
                    source_event(
                        content=content, source_event_key=key, role="tool", origin="tool_observation", occurred_at=stamp
                    ),
                    scope_id="TEST-scope",
                    persisted_at=stamp,
                )
                refs[key] = w.ref
                conn.execute(
                    "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                    "VALUES ('embed',?,?,?,'" + state + "',?)",
                    (w.ref, 1, "TEST-scope", stamp),
                )
        deleted: list[str] = []
        store = SimpleNamespace(delete_by_ids=deleted.extend)
        cfg = SimpleNamespace(
            vector=SimpleNamespace(tool_output_retention_days=180, storage_dir=tmp_path / "vec"),
            embedding_space_id=lambda: "sp",
        )
        now = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
        # Pass 1 scans page (0,2]: expires k2 as repeat and advances cursor to 2 (no livelock while catching up).
        r1 = vector_retention.expire_if_due(store, cfg, core.storage, ctx, available_seconds=20.0, now=now)
        assert r1 is not None and r1["expired"] == 1 and r1["backlog"] is True and r1["phase2_cursor"] == 2
        assert r1["database_id"] is not None
        # Pass 2 reaches tail (2,4]: expires k4 as omitted, clears backlog, and clamps cursor behind tail pending k3.
        r2 = vector_retention.expire_if_due(store, cfg, core.storage, ctx, available_seconds=20.0, now=now)
        assert r2 is not None and r2["expired"] == 1 and r2["backlog"] is False and r2["phase2_cursor"] == 2
        assert set(deleted) == {f"p10:{refs['k2']}@1:sp", f"p10:{refs['k4']}@1:sp"}
        # Transient failure must preserve committed phase2_cursor and database_id instead of resetting to 0.
        failing_store = SimpleNamespace(delete_by_ids=lambda _ids: (_ for _ in ()).throw(RuntimeError("busy")))
        with core.storage.write(tool_ctx) as tx:
            tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE subject_ref=?", (refs["k3"],))
        r_fail = vector_retention.expire_if_due(
            failing_store, cfg, core.storage, ctx, available_seconds=20.0, now=now + timedelta(hours=2)
        )
        assert r_fail is not None and r_fail["outcome"] == "failed" and r_fail["phase2_cursor"] == 2
        # Retry after failure resumes from cursor=2 and catches k3 as repeat.
        r3 = vector_retention.expire_if_due(
            store, cfg, core.storage, ctx, available_seconds=20.0, now=now + timedelta(hours=2, minutes=6)
        )
        assert r3 is not None and r3["expired"] == 1 and r3["by_reason"] == {"repeat": 1} and r3["phase2_cursor"] == 4
        # Swapping database_id invalidates the saved cursor (strict equality).
        with core.storage.write(tool_ctx) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET database_id='swapped-db-id' WHERE singleton=1")
        r4 = vector_retention.expire_if_due(
            store, cfg, core.storage, ctx, available_seconds=20.0, now=now + timedelta(hours=4)
        )
        assert r4 is not None and r4["database_id"] == "swapped-db-id" and r4["backlog"] is True
        assert r4["phase2_cursor"] == 2  # Restarted from 0 and scanned first 2-row page!
        # Changing retention_days followed by a transient failure must NOT graft the old cursor onto the new window.
        cfg_wide = SimpleNamespace(
            vector=SimpleNamespace(tool_output_retention_days=365, storage_dir=tmp_path / "vec"),
            embedding_space_id=lambda: "sp",
        )
        r_wide_fail = vector_retention.expire_if_due(
            SimpleNamespace(delete_by_ids=lambda _ids: None),
            cfg_wide,
            SimpleNamespace(
                read=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("transient")),
            ),
            ctx,
            available_seconds=20.0,
            now=now + timedelta(hours=5),
        )
        assert r_wide_fail is not None and r_wide_fail["outcome"] == "failed"
        assert "phase2_cursor" not in r_wide_fail


def test_vector_retention_page2_interrupt_preserves_page1_hits(tmp_path: Path, monkeypatch) -> None:
    """An interrupt on Phase-2 page 2 must still delete & record page 1's expired rows instead of dropping them."""
    monkeypatch.setattr(vector_retention, "SCAN_PAGE_SOURCES", 2)
    monkeypatch.setattr(vector_retention, "CATCHUP_SCAN_SECONDS", 10.0)
    with _open_core(tmp_path / "ret_p2_int") as (core, ctx, _binding_obj):
        tool_ctx = replace(ctx, actor_origin="tool_observation")
        refs: dict[str, str] = {}
        with core.storage.write(tool_ctx) as tx:
            conn = tx._check(write=True)
            for idx, (key, content) in enumerate(
                (
                    ("a1", "Tool execution summary (bash): output omitted"),
                    ("a2", "normal output"),
                    ("a3", "normal output"),
                    ("a4", "Tool execution summary (bash): output omitted"),
                ),
                1,
            ):
                stamp = f"2026-12-30T0{idx}:00:00+00:00"
                w = tx.sources.put_source(
                    source_event(
                        content=content, source_event_key=key, role="tool", origin="tool_observation", occurred_at=stamp
                    ),
                    scope_id="TEST-scope",
                    persisted_at=stamp,
                )
                refs[key] = w.ref
                conn.execute(
                    "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                    "VALUES ('embed',?,?,?,'done',?)",
                    (w.ref, 1, "TEST-scope", stamp),
                )
        real_read = core.storage.read
        page_calls = {"n": 0}

        class _InterruptOnPage2Conn:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, params=()):
                if "WHERE e.rowid>? AND e.rowid<=?" in sql:
                    page_calls["n"] += 1
                    if page_calls["n"] == 2:
                        raise sqlite3.OperationalError("interrupted")
                return self._inner.execute(sql, params)

            def __getattr__(self, name):
                return getattr(self._inner, name)

        @contextmanager
        def _wrapped_read(c, *, remaining_seconds=None):
            with real_read(c, remaining_seconds=remaining_seconds) as tx:
                orig = tx._check
                tx._check = lambda write=False: _InterruptOnPage2Conn(orig(write=write))
                yield tx

        monkeypatch.setattr(core.storage, "read", _wrapped_read)
        deleted: list[str] = []
        scan_state = {"after_id": 0, "prior_database_id": None, "max_scan_seconds": 10.0}
        by_reason = vector_retention.expire_tool_vectors(
            core.storage,
            ctx,
            deleted.extend,
            embedding_space="sp",
            cutoff="2026-06-01T00:00:00+00:00",
            limit=100,
            remaining_seconds=10.0,
            scan_state=scan_state,
        )
        assert by_reason == {"omitted": 1}
        assert deleted == [f"p10:{refs['a1']}@1:sp"]
        assert scan_state["cursor_source_id"] == 2 and scan_state["has_more"] is True


def test_session_brief_deadline_interrupt_and_version_first_plan(tmp_path: Path) -> None:
    """SessionStart brief honors SQLite deadline cutoffs, avoids caching timeout, and filters versions first."""
    from scope_recall.core import session_brief

    with _open_core(tmp_path / "brief_cutoff") as (core, ctx, _binding_obj):
        with core.storage.write(ctx) as tx:
            session_brief.rebuild_scope(tx, "TEST-scope", "2026-12-31T00:00:00Z")
        with core.storage.read(ctx) as tx:
            clock = SimpleNamespace(utc_now=lambda: "2026-12-31T00:00:00Z", monotonic=lambda: 100.0)
            res = session_brief.read_snapshot(tx, clock, ctx, remaining_seconds=0.0, deliver=True)
            assert res["text"] == "" and res["items"] == []
            assert res.get("delivery_reason") == "deadline_exceeded"
            assert "_epoch" not in res
            specs, _prepared = session_brief._manifest_window_specs(["TEST-scope"], "2026-12-31T00:00:00Z", ctx)
            pref_sql = dict((kind, sel) for kind, sel, _ord, _p in specs)["preference"]
            assert "CROSS JOIN claim_versions v" in pref_sql and "LIMIT -1 OFFSET 0) c WHERE" in pref_sql


def test_recall_channels_claim_slice_preserves_vector_channel(tmp_path: Path) -> None:
    """A slow claim channel interrupted by its sub-slice records a claim gap and still leaves budget for vector."""
    from scope_recall.core.recall_channels import ChannelBudget, RecallChannels
    from scope_recall.core.retrieval import CandidateRef, SearchContext, SearchLimits

    with _open_core(tmp_path / "claim_slice") as (core, ctx, _binding_obj):
        ticks = [0.0]

        class _StepClock:
            def monotonic(self) -> float:
                return ticks[0]

        class _SlowClaimReader:
            def exact(self, tx, context, *, limit):
                return ()

            def lexical(self, tx, context, *, limit):
                return ()

            def claims(self, tx, context, *, limit):
                ticks[0] = 0.6  # Crosses claim's 45% sub-slice while context.deadline=1.0 still has 0.4s left.
                raise TimeoutError("claim slice exhausted")

            def recent(self, tx, context, *, limit):
                return ()

        vector_called: list[float] = []

        class _StubVector:
            available = True

            def search(self, context, *, limit, remaining_seconds, **kw):
                vector_called.append(remaining_seconds)
                return (CandidateRef("event", "ev-1", 1, "vector", rank=1, vector_score=0.9, embedding_space="sp"),)

        channels = RecallChannels(
            core.storage, vector_port=_StubVector(), clock=_StepClock(), storage_reader=_SlowClaimReader()
        )
        sc = SearchContext("test query", "auto", None, (), SearchLimits(), 1.0, "2026-12-31T00:00:00Z", ctx)
        gaps: list[str] = []
        with core.storage.read(ctx) as tx:
            seeds = channels._collect(tx, sc, gaps, seen=set(), budget=ChannelBudget(sc.limits))
        assert vector_called and vector_called[0] > 0.2
        assert "deadline_exceeded_claim" in gaps
        assert "deadline_exceeded_collect" not in gaps
        assert seeds == () or any(c.ref == "ev-1" for c in seeds)


def test_runtime_replay_ingress_widens_page_on_full_worker_budget(monkeypatch) -> None:
    """Worker _replay_ingress scales limit=32/12s only with ample slack and protects tight model-reserve configs."""
    from scope_recall.core import capture_inbox
    from scope_recall.runtime.instance import RuntimeInstance

    recorded: list[tuple[str, int, float]] = []

    def _fake_replay(storage, clock, ctx, *, authorize, admission_policy=None, limit=8, remaining_seconds=1.0):
        recorded.append(("replay", limit, remaining_seconds))
        return ()

    def _fake_conflict(storage, clock, ctx, *, authorize, admission_policy=None, limit=8, remaining_seconds=1.0):
        recorded.append(("conflict", limit, remaining_seconds))
        return ()

    monkeypatch.setattr(capture_inbox, "replay_inbox", _fake_replay)
    monkeypatch.setattr(capture_inbox, "resolve_conflicted_ingress", _fake_conflict)
    inst = SimpleNamespace(
        config=SimpleNamespace(context=lambda: "ctx", request_seconds=30.0, model_request_seconds=90.0),
        core=SimpleNamespace(storage="st", clock="clk", config=SimpleNamespace(admission_policy=None)),
        _ingress_authorizer=lambda _hs: ("s1",),
        ingress_receipts=(),
    )
    assert RuntimeInstance._replay_ingress(inst, 180.0) == ()
    assert recorded == [("replay", 32, 12.0), ("conflict", 16, 4.0)]
    # Tight config: model_request_seconds=170 + finalize margin leaves < 8s slack -> stay bounded at limit=8, 2.0s.
    recorded.clear()
    inst.config = SimpleNamespace(context=lambda: "ctx", request_seconds=45.0, model_request_seconds=170.0)
    assert RuntimeInstance._replay_ingress(inst, 180.0) == ()
    assert recorded == [("replay", 8, 2.0), ("conflict", 8, 2.0)]
    # Short pass: stays bounded at limit=8, budget/4.
    recorded.clear()
    inst.config = SimpleNamespace(context=lambda: "ctx", request_seconds=30.0, model_request_seconds=None)
    assert RuntimeInstance._replay_ingress(inst, 4.0) == ()
    assert recorded == [("replay", 8, 1.0), ("conflict", 8, 1.0)]


def test_record_unanswerable_replaces_superseded_synchronous_rejections(tmp_path: Path) -> None:
    """_record_unanswerable keeps one sync rejection via the candidate index without scanning UNIQUE(work_id)."""
    from scope_recall.core.candidate_lifecycle import RULE_VERSION
    from scope_recall.core.candidate_tables import SYNCHRONOUS_UNANSWERABLE_REASONS_SQL

    with _open_core(tmp_path / "unanswerable_prune") as (core, ctx, _binding_obj):
        ev1 = core.record_event(
            ctx,
            source_event(content="seed note", source_event_key="u1", occurred_at="2026-12-30T01:00:00+00:00"),
            scope_id="TEST-scope",
        )
        s1_ref = ev1.event_refs[0].ref
        c_ref = _seed_candidate(
            core,
            ctx,
            "sync_prune",
            (s1_ref, 1, "seed note"),
            {
                "reason": "repeat_without_restatement",
                "last_ev": "2026-12-30T01:00:00Z",
                "last_eval": "2026-12-30T01:00:00Z",
                "updated": "2026-12-30T01:00:00Z",
            },
        )
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            # Verify the live DELETE plan hits (candidate_ref, candidate_revision), NEVER UNIQUE(work_id).
            plan = [
                row[3]
                for row in conn.execute(
                    f"""EXPLAIN QUERY PLAN DELETE FROM candidate_evaluations
                        WHERE evaluation_id IN (
                            SELECT ce.evaluation_id FROM candidate_evaluations ce
                            WHERE ce.candidate_ref=? AND ce.candidate_revision=? AND ce.evaluation_id<?
                              AND +ce.state='waiting_evidence' AND +ce.work_id IS NULL
                              AND ce.model_attempted_at IS NULL AND ce.result_digest IS NULL
                              AND ce.reason IN ({SYNCHRONOUS_UNANSWERABLE_REASONS_SQL})
                              AND NOT EXISTS (
                                  SELECT 1 FROM work_items w
                                  WHERE w.work_type='evaluate_candidate'
                                    AND w.subject_ref='candidate:'||ce.candidate_ref
                                    AND w.subject_revision=ce.evaluation_id
                              )
                            LIMIT 256
                        )""",
                    (c_ref, 1, 999),
                ).fetchall()
            ]
            assert any("(candidate_ref=? AND candidate_revision=?)" in step for step in plan), plan
            assert not any("(work_id=?" in step or "candidate_evaluation_state" in step for step in plan), plan

            # Plant a model-attempted row and a work-linked synchronous row; neither may be pruned.
            conn.execute(
                "INSERT INTO candidate_evaluations(candidate_ref,candidate_revision,evidence_fingerprint,"
                "evidence_refs_json,rule_version,memory_epoch,state,reason,created_at,completed_at,model_attempted_at) "
                "VALUES (?,1,'fp-model','[]',?,0,'waiting_evidence','insufficient_evidence',"
                "'2026-12-30T01:00:00Z','2026-12-30T01:00:00Z','2026-12-30T01:00:00Z')",
                (c_ref, RULE_VERSION),
            )
            w_id = conn.execute(
                "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                "VALUES ('evaluate_candidate',?,999,'TEST-scope','done','2026-12-30T01:00:00Z') RETURNING work_id",
                ("candidate:" + c_ref,),
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO candidate_evaluations(candidate_ref,candidate_revision,evidence_fingerprint,"
                "evidence_refs_json,rule_version,memory_epoch,state,reason,work_id,created_at,completed_at) "
                "VALUES (?,1,'fp-work','[]',?,0,'waiting_evidence','repeat_without_restatement',?,"
                "'2026-12-30T01:00:00Z','2026-12-30T01:00:00Z')",
                (c_ref, RULE_VERSION, w_id),
            )
            cand_stub = SimpleNamespace(ref=c_ref, revision=1)
            for idx in range(1, 6):
                tx.candidates._record_unanswerable(
                    cand_stub,
                    ((s1_ref, 1),),
                    f"fp-sync-{idx}",
                    "repeat_without_restatement" if idx % 2 else "value_not_in_evidence",
                    epoch=idx,
                    now=f"2026-12-30T0{idx}:00:00Z",
                    rule_version=RULE_VERSION,
                )
            rows = conn.execute(
                "SELECT evidence_fingerprint, work_id, model_attempted_at FROM candidate_evaluations "
                "WHERE candidate_ref=? AND candidate_revision=1 ORDER BY evaluation_id",
                (c_ref,),
            ).fetchall()
            # Exactly 3 rows remain: the model-attempted row, the work-linked row, and ONLY the latest fp-sync-5!
            assert len(rows) == 3
            fps = [r[0] for r in rows]
            assert "fp-model" in fps
            assert "fp-work" in fps
            assert "fp-sync-5" in fps
            assert all(f"fp-sync-{i}" not in fps for i in range(1, 5))
