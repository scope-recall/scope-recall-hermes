"""Focused regression tests covering all production hardening and concurrency regressions."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scope_recall.adapters.clients import ledger, local_endpoint, remote_client, remote_server, transcript
from scope_recall.adapters.clients.config import install_codex_scope_recall
from scope_recall.adapters.clients.handler import CodexHookHandler, _hook_core
from scope_recall.adapters.clients.hook_answer import server_own_vector_fault
from scope_recall.adapters.clients.record_reader import RecordLines
from scope_recall.contracts import ContractError, InstanceBinding, TrustedContext
from scope_recall.core import (
    CoreConfig,
    MemoryCore,
    candidate_sweeps,
    capture_inbox,
    consolidate,
    lexical_index,
    retrieval_storage,
    summary_storage,
    worker,
    worker_projection,
)
from scope_recall.core import capture_staging as staging
from scope_recall.core import session_brief as briefing
from scope_recall.core.candidate_intake import CandidateIntake
from scope_recall.core.candidate_sweeps import _DIRECT_EVIDENCE_SQL
from scope_recall.core.claims import Qualification
from scope_recall.core.consolidate import ConsolidationWorkFence, RejectedProposal
from scope_recall.core.delete_storage import DeleteTarget
from scope_recall.core.failure_retry import validation_feedback
from scope_recall.core.file_lock import advisory_file_lock
from scope_recall.core.recall_log_storage import LogPolicy, RecallLogStore
from scope_recall.core.recall_log_writer import RecallLogWriter
from scope_recall.core.recall_packet import compile_recall_packet
from scope_recall.core.retrieval import SearchContext, SearchLimits
from scope_recall.core.retrieval_storage import (
    RetrievalStorage,
    _posting_windows,
    _run_lexical_with_fallback,
    _searched_terms,
    cached_document_frequency,
    scope_digest,
)
from scope_recall.core.summary_validity import group_members
from scope_recall.core.transaction import Transaction
from scope_recall.core.vector_failure import vector_failure_label
from scope_recall.core.worker_outcomes import DerivationFence, record_error_detail
from scope_recall.core.worker_projection import _refusal_field
from scope_recall.maintenance import budget as budget_cli
from scope_recall.maintenance import doctor_store
from scope_recall.maintenance.doctor_report import DoctorReport
from scope_recall.runtime import vector_retention
from scope_recall.runtime.budget_reservations import release_unknown_reservations
from scope_recall.runtime.model_budget import (
    AuxiliaryBudgetLedger,
    BudgetPolicy,
    ModelPricing,
    initialize_auxiliary_budget_ledger,
)
from scope_recall.runtime.models import AuxiliaryModelError
from scope_recall.runtime.subscription_budget import SubscriptionBudgetLedger, SubscriptionBudgetPolicy
from scope_recall.vector import cache as vector_cache
from scope_recall.vector import search as vector_search
from scope_recall.vector import sqlite_store

from tests.v11_support import source_event


def _binding(root: Path) -> InstanceBinding:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    return InstanceBinding(
        agent_id="TEST-agent",
        installation_id="TEST-install",
        data_directory=data,
        scope_ids=frozenset({"TEST-scope"}),
        test_mode=True,
    )


def _ctx(binding: InstanceBinding, session_id: str = "TEST-session") -> TrustedContext:
    return TrustedContext(binding, session_id, binding.scope_ids, "human_direct")


@contextmanager
def _open_core(root: Path, session_id: str = "TEST-session"):
    binding = _binding(root)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    try:
        yield core, _ctx(binding, session_id), binding
    finally:
        core.recall_diagnostics.close()


# --- worker starvation, SQLite query plans & upkeep isolation -----------


def test_group_members_session_sql_forces_source_session_index(tmp_path):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST session summary member."), scope_id="TEST-scope")
    traced: list[str] = []
    with core.storage.read(ctx) as tx:
        conn = tx._check()
        conn.set_trace_callback(traced.append)
        try:
            group = {
                "kind": "session",
                "subject_ref": "TEST-session",
                "entry_id": "TEST-agent",
                "scope_id": "TEST-scope",
                "project_id": None,
                "branch_id": None,
            }
            group_members(tx, group)
            sql = traced[-1]
        finally:
            conn.set_trace_callback(None)
        plan = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + sql).fetchall()]
    assert any("source_session" in line for line in plan), plan
    assert all("source_scope_time" not in line for line in plan), plan
    core.recall_diagnostics.close()


def test_direct_evidence_sql_uses_indexed_pk_lookup_not_full_source_scan(tmp_path):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    with core.storage.read(ctx) as tx:
        conn = tx._check()
        query = _DIRECT_EVIDENCE_SQL.format(context="s.scope_id IN ('TEST-scope')")
        plan = [
            row["detail"]
            for row in conn.execute("EXPLAIN QUERY PLAN " + query, (json.dumps([["cand-1", 1]]),)).fetchall()
        ]
    assert all("SCAN s" not in line for line in plan), plan
    assert any("SEARCH s" in line for line in plan), plan
    core.recall_diagnostics.close()


def test_queue_summaries_stops_between_groups_when_remaining_exhausted(tmp_path):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    for idx in range(3):
        c = _ctx(binding, session_id=f"TEST-sess-{idx}")
        core.record_event(
            c,
            source_event(content=f"TEST message {idx}.", source_event_key=f"TEST-s-{idx}"),
            scope_id="TEST-scope",
        )
    checks = iter([1.0, 1.0, 1.0, 0.0, 0.0])
    with core.storage.write(ctx) as tx:
        summary_storage.queue_summaries(
            tx,
            now=core.clock.utc_now(),
            remaining=lambda: next(checks, 0.0),
        )
        pos_row = tx._check().execute("SELECT position FROM summary_backfill WHERE audience LIKE 'groups:%'").fetchone()
    assert pos_row is not None and pos_row[0] > 0
    core.recall_diagnostics.close()


def test_drain_worker_reports_budget_starved_when_reserve_exceeds_pass_budget(tmp_path):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST queued work item."), scope_id="TEST-scope")
    embed_port = SimpleNamespace(embed=lambda *a, **k: ([0.1] * 8,), space=lambda: {"id": "s", "dimensions": 8})
    receipt = worker.drain_worker(
        core.storage,
        core.clock,
        ctx,
        config=worker.WorkerConfig(
            owner_id="TEST-worker",
            max_items=4,
            request_seconds=20.0,
            model_request_seconds=20.0,
        ),
        embed=embed_port,
        remaining_seconds=2.0,
    )
    assert receipt.processed == 0
    assert receipt.budget_starved is True
    core.recall_diagnostics.close()


def test_vector_retention_interrupts_when_budget_is_exhausted(tmp_path, monkeypatch):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.executemany(
            "INSERT INTO source_events(event_id,source_event_key,source_group_key,source_revision,scope_id,session_id,"
            "entry_id,origin,role,content,content_sha256,event_sha256,occurred_at,recorded_at,persisted_at,"
            "time_precision,capture_state,extra_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    f"event-tool-{idx}",
                    f"key-tool-{idx}",
                    f"group-tool-{idx}",
                    1,
                    "TEST-scope",
                    "TEST-session",
                    "TEST-agent",
                    "tool_observation",
                    "tool",
                    f"TEST tool payload {idx} " * 5,
                    f"{idx:064x}",
                    f"{idx:064x}",
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00Z",
                    "instant",
                    "complete",
                    "{}",
                )
                for idx in range(500)
            ],
        )
    # Advance vector_retention's monotonic clock immediately past deadline so progress_handler triggers.
    ticks = iter([100.0, 200.0, 200.0, 200.0])
    monkeypatch.setattr(vector_retention.time, "monotonic", lambda: next(ticks, 200.0))
    with pytest.raises(TimeoutError, match="vector retention deadline exceeded"):
        vector_retention.expire_tool_vectors(
            core.storage,
            ctx,
            lambda _ids: None,
            embedding_space="TEST-space",
            cutoff="2099-01-01T00:00:00Z",
            limit=10,
            remaining_seconds=1.0,
        )
    core.recall_diagnostics.close()


# --- BLAS vector scoring & Windows _collect GC --------------------------


def test_vector_search_score_block_blas_einsum_matches_reference():
    rng = np.random.default_rng(42)
    coarse = rng.standard_normal((128, 32)).astype(np.float32)
    query = rng.standard_normal(64).astype(np.float32)
    coarse_query = rng.standard_normal(32).astype(np.float32)
    part = SimpleNamespace(coarse=coarse)
    out = np.empty(128, dtype=np.float64)
    vector_search._score_block(part, query, coarse_query, 0, 128, out)
    expected = np.einsum("ij,j->i", coarse, coarse_query, dtype=np.float32, optimize=False)
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)
    # Empty slice does not fail.
    empty = np.empty(0, dtype=np.float64)
    vector_search._score_block(part, query, coarse_query, 5, 5, empty)


def test_mapped_index_collect_does_not_starve_past_locked_old_files(tmp_path, monkeypatch):
    idx_obj = vector_cache.MappedIndex(tmp_path / "vectors.sqlite3", 8)
    root = idx_obj.root
    root.mkdir(parents=True)
    locked_names: set[str] = set()
    for idx in range(12):
        f = root / f"{'a' * 32}-{idx:064x}.raw.f32"
        f.write_bytes(b"x")
        if idx < 5:
            locked_names.add(f.name)
    real_unlink = Path.unlink

    def selective_unlink(self, *args, **kwargs):
        if self.name in locked_names:
            raise PermissionError("simulated Windows lock")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", selective_unlink)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE vector_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("INSERT INTO vector_meta(key, value) VALUES('cache_generation', ?)", ("b" * 32,))
    db.execute("INSERT INTO vector_meta(key, value) VALUES('cache_collect_pending', '1')")
    idx_obj._collect(db, max_files=4)
    remaining = sorted(p.name for p in root.glob("*.raw.f32"))
    # All 5 locked files remain, but unlocked old files behind them were still collected.
    assert len(remaining) == 8
    assert all(name in remaining for name in locked_names)
    db.close()


# --- recall DF dedup, vector deadline classification & budget share -----


def test_server_own_vector_fault_excludes_request_deadline_timeouts():
    search_label = vector_failure_label(TimeoutError("vector search deadline exhausted"))
    embed_label = vector_failure_label(TimeoutError("query embedding stage deadline exhausted"))
    assert search_label == "TimeoutError:search_deadline"
    assert embed_label == "TimeoutError:embedding_deadline"
    assert server_own_vector_fault(f"vector_error:{search_label}") is False
    assert server_own_vector_fault(f"vector_error:{embed_label}") is False
    assert server_own_vector_fault("vector_error:TimeoutError:helper_request_deadline") is False
    # Server-local open failure and runtime crashes remain server-own faults.
    assert server_own_vector_fault("vector_error:TimeoutError:helper_open_deadline") is True
    assert server_own_vector_fault("vector_error:RuntimeError") is True


def test_cached_document_frequency_reuses_snapshot_counts_and_requeries_higher_cap(tmp_path, monkeypatch):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    for idx in range(5):
        core.record_event(
            ctx,
            source_event(content=f"TEST telescope calibration step {idx}.", source_event_key=f"TEST-df-{idx}"),
            scope_id="TEST-scope",
        )
    calls: list[tuple[tuple[str, ...], int | None]] = []
    real_df = lexical_index.document_frequency

    def spy_df(conn, terms, *, limit=None):
        calls.append((tuple(terms), limit))
        return real_df(conn, terms, limit=limit)

    monkeypatch.setattr(lexical_index, "document_frequency", spy_df)
    with core.storage.read(ctx) as tx:
        conn = tx._check()
        first = cached_document_frequency(tx, ("telescope", "calibration", "nonexistent"), limit=20)
        assert first == {"telescope": 5, "calibration": 5}
        assert len(calls) == 1
        # Lower/equal cap or exact lookup for non-saturated terms hits cache with 0 SQL calls.
        assert cached_document_frequency(tx, ("telescope", "nonexistent"), limit=10) == {"telescope": 5}
        assert cached_document_frequency(tx, ("telescope", "calibration"), limit=None) == {
            "telescope": 5,
            "calibration": 5,
        }
        assert _posting_windows(conn, ("telescope", "calibration"), tx=tx) == {}
        assert _searched_terms(tx, ("telescope", "calibration"))[0] == ("telescope", "calibration")
        assert len(calls) == 1
        # A saturated term queried at cap=2 re-queries when a higher cap is requested.
        tx2_terms = ("step",)
        assert cached_document_frequency(tx, tx2_terms, limit=2) == {"step": 2}
        assert len(calls) == 2
        assert cached_document_frequency(tx, tx2_terms, limit=2) == {"step": 2}
        assert len(calls) == 2
        assert cached_document_frequency(tx, tx2_terms, limit=10) == {"step": 5}
        assert len(calls) == 3
    core.recall_diagnostics.close()


def test_vector_candidates_grants_at_least_88_percent_of_remaining_collection_slot(tmp_path):
    binding = _binding(tmp_path)
    seen: list[float] = []

    class SpyVector:
        available = True

        def search(self, context, *, limit, remaining_seconds):
            seen.append(remaining_seconds)
            return ()

    clock = SimpleNamespace(monotonic=lambda: 100.0, utc_now=lambda: "2026-12-01T00:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock, vectors=SpyVector())
    ctx = SearchContext(
        "TEST observatory",
        "auto",
        None,
        (),
        SearchLimits(),
        101.5,
        "2026-12-01T00:00:00Z",
        _ctx(binding),
    )
    core.recall_pipeline._vector_candidates(ctx, [])
    assert seen and seen[0] == pytest.approx(1.32)
    core.recall_diagnostics.close()


# --- remote client logging, handler diagnostics close & busy fallback ---


def test_remote_private_batch_logs_failure_class_instead_of_swallowing(tmp_path, monkeypatch):
    logs: list[str] = []
    monkeypatch.setattr(remote_client, "_log", lambda _cfg, msg: logs.append(msg))
    monkeypatch.setattr(remote_client, "read_token", lambda _cfg: "tok")

    class FailingConn:
        def __init__(self, *a, **k):
            self.sock = None

        def connect(self):
            pass

        def request(self, *a, **k):
            raise TimeoutError("simulated remote link stall")

        def close(self):
            pass

    monkeypatch.setattr(remote_client.http.client, "HTTPConnection", FailingConn)
    cfg = {"url": "http://127.0.0.1:9999", "host": "codex", "state_dir": tmp_path}
    body = {"payload": {"hook_event_name": "Stop", "session_id": "TEST-s1"}}
    assert remote_client._private_batch(cfg, body, ["2026-12-01T00:00:00Z"], 10.0) is None
    assert any("private check failed (TimeoutError)" in line for line in logs), logs


def test_handler_close_closes_owned_recall_diagnostics_without_runtime(tmp_path):
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    hook = CodexHookHandler(cfg)
    assert hook._owned_core is hook.core
    hook.close()
    assert hook._owned_core is None
    assert hook.core.recall_diagnostics.writer.closed is True


def test_remote_server_private_check_closes_transient_recall_diagnostics(tmp_path, monkeypatch):
    binding = _binding(tmp_path)
    closed: list[bool] = []

    class SpyCore:
        def __init__(self, _cfg):
            self.recall_diagnostics = SimpleNamespace(close=lambda: closed.append(True))

        def private_check(self, _ctx, _times, **_kw):
            return {"mode": "none", "capture_blocked": False, "recall_blocked": False}

    fake_client = SimpleNamespace(
        to_binding=lambda: binding,
        entry_id="TEST-entry",
        installation_id=binding.installation_id,
        agent_id=binding.agent_id,
        scope_ids=binding.scope_ids,
    )
    monkeypatch.setattr(remote_server, "load_shared_client", lambda *a, **k: fake_client)
    monkeypatch.setattr(
        remote_server,
        "resolve_runtime_audience",
        lambda _c, _p: SimpleNamespace(allowed_scope_ids=binding.scope_ids),
    )
    monkeypatch.setattr(remote_server, "resolve_remote_project", lambda *a, **k: (None, "unverified"))
    monkeypatch.setattr(remote_server, "trusted_context", lambda *a, **k: _ctx(binding))
    monkeypatch.setattr("scope_recall.core.MemoryCore", SpyCore)
    cfg = remote_server.RemoteServerConfig(tmp_path, "codex", "127.0.0.1", 1, "0" * 64)
    answer = remote_server.private_check(cfg, {"session_id": "TEST-s", "times": []})
    assert answer["capture_blocked"] is False
    assert closed == [True]


def test_record_reader_remote_falls_back_to_inbox_when_writer_lease_busy(tmp_path, monkeypatch):
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    hook = CodexHookHandler(cfg)
    real_write = hook.core.storage.write

    def busy_write(*args, **kwargs):
        raise ContractError("STORAGE_UNAVAILABLE", "writer_busy")

    monkeypatch.setattr(hook.core.storage, "write", busy_write)
    stage_dir = cfg.data_directory / staging.STAGING_DIRECTORY
    try:
        audience = hook.audience_of({"cwd": str(tmp_path / "project")})
        # Default RecordLines (local ledger replay path) must NOT fall back to capture-staging.
        local_remote = RecordLines(start=0, lines=[])
        settled_local = hook.record_reader._captured_for_good(
            hook.context(audience, "TEST-s", "human_direct"),
            audience,
            source_event(content="TEST busy local replay turn", source_event_key="TEST-local-busy"),
            hook.clock.monotonic() + 5.0,
            remote=local_remote,
        )
        assert settled_local is False
        assert hook.diagnostics.capture_error_code == "STORAGE_UNAVAILABLE"
        assert not (stage_dir.is_dir() and list(stage_dir.glob("*.json")))

        # Real remote HTTP upload (allow_inbox_fallback=True) falls back through real hook.capture -> _stage().
        wire_remote = RecordLines(start=0, lines=[], allow_inbox_fallback=True)
        settled_remote = hook.record_reader._captured_for_good(
            hook.context(audience, "TEST-s", "human_direct"),
            audience,
            source_event(content="TEST busy remote stop turn", source_event_key="TEST-remote-busy"),
            hook.clock.monotonic() + 5.0,
            remote=wire_remote,
        )
        assert settled_remote is True
        assert hook.diagnostics.capture_settled is True
        assert hook.diagnostics.capture_disposition == "queued"
        assert hook.diagnostics.capture_error_code is None
        assert hook.diagnostics.capture_error_detail is None
        assert wire_remote.outcomes == {"queued": 1}
        assert len(list(stage_dir.glob("*.json"))) == 1
    finally:
        monkeypatch.setattr(hook.core.storage, "write", real_write)
        hook.close()


# --- recall.sqlite3 contention retry & LogPolicy propagation ------------


def test_recall_log_writer_survives_brief_write_lock_contention(tmp_path):
    path = tmp_path / "recall.sqlite3"
    store = RecallLogStore(path)
    writer = RecallLogWriter(store)
    held = threading.Event()

    def hold_lock():
        with advisory_file_lock(path.with_suffix(".write.lock"), timeout_seconds=1.0):
            held.set()
            time.sleep(0.12)

    blocker = threading.Thread(target=hold_lock)
    blocker.start()
    try:
        assert held.wait(2.0)
        writer.submit(
            {
                "ref": "TEST-retry-ok",
                "timestamp": "2026-12-01T12:00:00Z",
                "installation_id": "TEST",
                "session_id": "TEST",
                "request_id": "TEST-req",
            }
        )
        assert writer.flush(timeout=3.0)
    finally:
        blocker.join(2.0)
        writer.close(timeout=2.0)
    assert writer.write_failures == 0
    assert writer.written == 1
    assert any(row["ref"] == "TEST-retry-ok" for row in store.list())


def test_hook_core_propagates_configured_recall_log_policy(tmp_path):
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    binding = cfg.to_binding()
    rc_path = binding.data_directory / "runtime-config.json"
    rc_path.write_text(
        json.dumps(
            {
                "binding": {
                    "agent_id": binding.agent_id,
                    "installation_id": binding.installation_id,
                    "data_directory": str(binding.data_directory),
                    "scope_ids": sorted(binding.scope_ids),
                    "test_mode": binding.test_mode,
                    "installation_kind": binding.installation_kind,
                },
                "session_id": "TEST-s",
                "allowed_scope_ids": sorted(binding.scope_ids),
                "recall_log_days": 14,
                "recall_log_bytes": 262144,
                "recall_log_queue": 64,
            }
        ),
        encoding="utf-8",
    )
    core = _hook_core(cfg, clock=None, runtime_config_path=rc_path)
    try:
        assert core.config.recall_log_policy == LogPolicy(14, 262144, 64)
    finally:
        core.recall_diagnostics.close()


# --- transcript deadline, ledger pagination, staging .tmp, abandoned budget & doctor ---


def test_transcript_read_stops_at_line_boundary_when_max_seconds_elapsed(tmp_path):
    record = tmp_path / "rollout.jsonl"
    row1 = json.dumps({"type": "user", "message": {"role": "user", "content": "TEST one"}, "uuid": "u1"}) + "\n"
    row2 = json.dumps({"type": "user", "message": {"role": "user", "content": "TEST two"}, "uuid": "u2"}) + "\n"
    record.write_text(row1 + row2, encoding="utf-8", newline="\n")
    page = transcript.read(record, 0, max_seconds=0.0)
    assert len(page) == 1
    assert page[0][0] == len(row1.encode("utf-8"))


def test_ledger_reconcile_forward_progress_on_deadline_stays_ready(tmp_path, monkeypatch):
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    record = tmp_path / "rollout-TEST.jsonl"
    now = "2026-12-01T12:00:00Z"
    rows = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-s", "cwd": str(tmp_path / "project")}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST first line"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST second line"}],
            },
        },
    ]
    record.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    real_record = MemoryCore.record_event
    seen = []

    def deadline_on_second(self, context, value, **kwargs):
        seen.append(value.get("content"))
        if len(seen) == 2:
            raise ContractError("DEADLINE_EXCEEDED")
        return real_record(self, context, value, **kwargs)

    monkeypatch.setattr(MemoryCore, "record_event", deadline_on_second)
    state = ledger._reconcile(cfg, record, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state == "ready"
    cursor = transcript.Cursor(cfg.data_directory, "TEST-s", record)
    saved = json.loads(cursor.path.read_text(encoding="utf-8"))
    assert saved["last_error_code"] is None
    assert saved["offset"] > 0


def test_capture_staging_prunes_stale_tmp_files_only(tmp_path):
    storedir = tmp_path / "store"
    db = storedir / "memory.sqlite3"
    storedir.mkdir()
    db.write_bytes(b"")
    stage_dir = storedir / staging.STAGING_DIRECTORY
    stage_dir.mkdir()
    stale = stage_dir / ".sr.stale001.tmp"
    fresh = stage_dir / ".sr.fresh001.tmp"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")
    old_time = time.time() - 3600
    os.utime(stale, (old_time, old_time))
    body = {
        "context": {"project_id": None, "branch_id": None},
        "entry_state_version": 1,
    }
    assert staging.keep(storedir, db, "TEST-scope", "tok1", body) is True
    assert not stale.exists()
    assert fresh.exists()
    assert staging.clear_all(storedir) == 1
    assert not fresh.exists()


def test_release_unknown_reservations_include_abandoned_opt_in(tmp_path):
    ledger_path = tmp_path / "budget.sqlite3"
    policy = BudgetPolicy(
        batch="TEST-batch",
        cap_micro_usd=10_000_000,
        total_input_cap=None,
        total_output_cap=None,
        total_call_cap=None,
        max_request_bytes=65536,
        default_reserve_input=1000,
        default_reserve_output=500,
        model_reserve_output={},
        model_token_caps={},
        pricing={"m1": ModelPricing(1000, 2000)},
        approved_models=frozenset({"m1"}),
    )
    initialize_auxiliary_budget_ledger(ledger_path, policy)
    ledger_obj = AuxiliaryBudgetLedger(ledger_path, policy)
    now_ns = int(datetime(2026, 12, 20, 12, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    old_ns = now_ns - 3600 * 1_000_000_000
    cutoff_ns = now_ns - 600 * 1_000_000_000
    try:
        with ledger_obj._write_transaction(deadline=None) as db:
            db.execute(
                "INSERT INTO requests(model,reserved_input,reserved_output,charge_micro_usd,status,started_ns) "
                "VALUES('m1', 1000, 500, 2000, 'reserved_before_network', ?)",
                (old_ns,),
            )
        # Default strictly excludes reserved_before_network.
        default_preview = release_unknown_reservations(ledger_obj, before_ns=cutoff_ns, apply=False, now_ns=now_ns)
        assert default_preview["totals"]["requests"] == 0
        # Explicit opt-in includes and releases it cleanly.
        opt_in = release_unknown_reservations(
            ledger_obj, before_ns=cutoff_ns, apply=True, now_ns=now_ns, include_abandoned=True
        )
        assert opt_in["totals"]["requests"] == 1
        assert opt_in["totals"]["charge_micro_usd"] == 2000
        after = release_unknown_reservations(
            ledger_obj, before_ns=cutoff_ns, apply=False, now_ns=now_ns, include_abandoned=True
        )
        assert after["totals"]["requests"] == 0
    finally:
        ledger_obj.close()


def test_worker_refusal_field_and_bounded_error_detail_default():
    exc = AuxiliaryModelError("http_status", detail="400")
    field = _refusal_field(exc)
    assert field == "http_status_400"
    assert validation_feedback("http_400", field)["field"] == "http_status_400"
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE work_error_details (detail_id INTEGER PRIMARY KEY, work_id INTEGER, lease_token INTEGER, "
        "stage TEXT, error_code TEXT, error_field TEXT, recorded_at TEXT)"
    )
    for idx in range(25):
        record_error_detail(conn, 1, idx, now="2026-12-01T00:00:00Z", stage="embed", code="http_400", field=field)
    assert conn.execute("SELECT count(*) FROM work_error_details WHERE work_id=1").fetchone()[0] == 16
    conn.close()


def test_doctor_check_storage_falls_back_when_source_count_times_out(tmp_path, monkeypatch):
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST doctor fallback source."), scope_id="TEST-scope")
    core.recall_diagnostics.close()

    real_status = Transaction.status

    def slow_source_count(
        self,
        *,
        include_all_projects=False,
        include_admission=False,
        include_queue_age=True,
        include_source_count=True,
    ):
        if include_admission or include_source_count:
            raise sqlite3.OperationalError("interrupted")
        return real_status(
            self,
            include_all_projects=include_all_projects,
            include_admission=include_admission,
            include_queue_age=include_queue_age,
            include_source_count=include_source_count,
        )

    monkeypatch.setattr(Transaction, "status", slow_source_count)
    report = DoctorReport(host="codex", status="ok")
    assert doctor_store.check_storage(report, binding, binding.data_directory) is True
    assert report.sources is None
    assert report.pending_work is not None and report.pending_work >= 1
    assert "storage_diagnostics_partial" in report.capability_gaps
    assert any(
        check.get("name") == "storage_diagnostics_budget" and "status_sources" in check.get("detail", "")
        for check in report.checks
    )


# --- Worker, staging, and budget regression coverage -------------------------


def test_drain_worker_upkeep_floor_does_not_starve_queued_work(tmp_path, monkeypatch):
    """exhausting upkeep_budget up to upkeep_floor must still allow claiming queued work."""
    binding = _binding(tmp_path)
    now_mono = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now_mono[0], utc_now=lambda: "2026-12-01T12:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST embed item after upkeep."), scope_id="TEST-scope")

    def slow_upkeep(*args, **kwargs):
        # Advance to exact upkeep_budget boundary (10.0 - 7.0 = 3.0) while leaving 7.0s == embed reserve.
        now_mono[0] = 103.0

    monkeypatch.setattr(worker, "_refresh_briefs", slow_upkeep)
    embed_port = SimpleNamespace(
        prepare_source=lambda source, *, remaining_seconds: [0.1] * 8,
        publish_source=lambda prepared, **kwargs: None,
    )
    try:
        receipt = worker.drain_worker(
            core.storage,
            clock,
            ctx,
            config=worker.WorkerConfig(
                owner_id="TEST-worker",
                max_items=4,
                request_seconds=2.0,
                model_request_seconds=2.0,
            ),
            embed=embed_port,
            remaining_seconds=10.0,
        )
        assert receipt.processed == 1
        assert receipt.completed == 1
        assert receipt.budget_starved is False
    finally:
        core.recall_diagnostics.close()


def test_group_members_succeeds_when_source_session_index_missing(tmp_path):
    """group_members must not raise OperationalError when source_session index is absent."""
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    receipt = core.record_event(ctx, source_event(content="TEST member without optional index."), scope_id="TEST-scope")
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        entry_id = conn.execute("SELECT entry_id FROM source_events LIMIT 1").fetchone()[0]
        conn.execute("DROP INDEX IF EXISTS source_session")
    with core.storage.read(ctx) as tx:
        members = group_members(
            tx,
            {
                "kind": "session",
                "subject_ref": "TEST-session",
                "entry_id": entry_id,
                "scope_id": "TEST-scope",
                "project_id": None,
                "branch_id": None,
            },
        )
    assert len(members) == 1
    assert members[0]["ref"] == receipt.event_refs[0].ref
    core.recall_diagnostics.close()


def test_ledger_reconcile_multi_page_secret_settled_and_skipped_lines_stay_ready(tmp_path, monkeypatch):
    """settled secret refusal and multi-line skipped progress before deadline both stay ready."""
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    now = "2026-12-01T12:00:00Z"
    project = str(tmp_path / "project")

    # Case A: page 1 ends on a settled SECRET_DETECTED refusal while page 2 remains in file -> stays "ready".
    secret_record = tmp_path / "rollout-secret.jsonl"
    secret_rows = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-sec", "cwd": project}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST api_key=sk-1234567890abcdefghijklmnop"}],
            },
        },
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST trailing safe line " + ("x" * 400)}],
            },
        },
    ]
    encoded_rows = [json.dumps(r) + "\n" for r in secret_rows]
    secret_record.write_text("".join(encoded_rows), encoding="utf-8", newline="\n")
    page1_limit = len((encoded_rows[0] + encoded_rows[1]).encode("utf-8"))
    real_read = transcript.read
    monkeypatch.setattr(transcript, "read", lambda *a, **k: real_read(*a, limit=page1_limit, **k))
    state_a = ledger._reconcile(cfg, secret_record, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state_a == "ready"
    saved_a = json.loads(transcript.Cursor(cfg.data_directory, "TEST-sec", secret_record).path.read_text("utf-8"))
    assert saved_a["last_error_code"] is None
    assert saved_a["offset"] == page1_limit

    # Case B: skipping >1 non-message lines before a DEADLINE_EXCEEDED stays "ready" rather than deferring 60s.
    monkeypatch.setattr(transcript, "read", real_read)
    skip_record = tmp_path / "rollout-skip.jsonl"
    skip_rows = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-skip", "cwd": project}},
        {"type": "ignored_tool_1", "timestamp": now, "payload": {"output": "ok"}},
        {"type": "ignored_tool_2", "timestamp": now, "payload": {"output": "ok"}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST user after skipped lines"}],
            },
        },
    ]
    skip_record.write_text("".join(json.dumps(r) + "\n" for r in skip_rows), encoding="utf-8", newline="\n")
    monkeypatch.setattr(
        MemoryCore, "record_event", lambda *a, **k: (_ for _ in ()).throw(ContractError("DEADLINE_EXCEEDED"))
    )
    state_b = ledger._reconcile(cfg, skip_record, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state_b == "ready"
    saved_b = json.loads(transcript.Cursor(cfg.data_directory, "TEST-skip", skip_record).path.read_text("utf-8"))
    assert saved_b["last_error_code"] is None
    assert saved_b["offset"] > 0


def test_candidate_sweeps_settled_to_schedule_executes_direct_evidence_sql(tmp_path, monkeypatch):
    """real settled_to_schedule execution matches between CROSS JOIN indexed scan and baseline."""
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    text = "TEST-subj property sharedtoken val1."
    receipt = core.record_event(ctx, source_event(content=text), scope_id="TEST-scope")
    src = receipt.event_refs[0]
    proposal = {
        "kind": "decision",
        "subject": "TEST-subj",
        "predicate": "property",
        "value_text": "val1",
        "conditions": [],
        "statement_kind": "decision",
        "valid_from": "2026-01-01T00:00:00Z",
        "valid_to": None,
        "evidence_spans": [{"source_ref": src.ref, "source_revision": src.revision, "quote": text}],
    }
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            proposal,
            Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
            recorded_at="2026-01-01T00:00:00Z",
        )
        tx.candidates.register(saved.ref, saved.revision, observed_at="2026-01-01T00:00:00Z")
        conn = tx._check(write=True)
        conn.execute("DELETE FROM candidate_evaluations")
        conn.execute(
            "UPDATE candidate_lifecycle SET processing_state='waiting_evidence',last_evidence_at='2026-01-01T00:00:00Z'"
        )
    with core.storage.read(ctx) as tx:
        monkeypatch.setattr(candidate_sweeps, "_INDEX_SCAN_MIN_ROWS", 999)
        baseline = tx.candidates.settled_to_schedule(now="2099-01-01T00:00:00Z")
        monkeypatch.setattr(candidate_sweeps, "_INDEX_SCAN_MIN_ROWS", 1)
        indexed = tx.candidates.settled_to_schedule(now="2099-01-01T00:00:00Z")
    assert baseline == ((saved.ref, saved.revision),)
    assert indexed == baseline
    core.recall_diagnostics.close()


def test_lexical_df_validates_limit_on_cache_hit_and_fallback_raises_on_exhausted_deadline(tmp_path):
    """invalid limit rejected even on cache hit; exhausted fallback raises TimeoutError."""
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST alpha beta"), scope_id="TEST-scope")
    with core.storage.read(ctx) as tx:
        assert cached_document_frequency(tx, ("alpha",), limit=10) == {"alpha": 1}
        with pytest.raises(ValueError, match="limit"):
            cached_document_frequency(tx, ("alpha",), limit=0)
    with pytest.raises(TimeoutError, match="lexical fallback deadline exhausted"):
        _run_lexical_with_fallback(lambda _w: [], {"alpha": 10}, lambda: 0.0)
    core.recall_diagnostics.close()


def test_recall_log_writer_close_returns_promptly_under_lock_contention(tmp_path):
    """close() sets closing event to abort transient retries within its timeout budget."""
    path = tmp_path / "recall.sqlite3"
    store = RecallLogStore(path)
    writer = RecallLogWriter(store)
    held = threading.Event()
    release = threading.Event()

    def hold_lock():
        with advisory_file_lock(path.with_suffix(".write.lock"), timeout_seconds=1.0):
            held.set()
            release.wait(2.0)

    blocker = threading.Thread(target=hold_lock)
    blocker.start()
    try:
        assert held.wait(2.0)
        writer.submit(
            {
                "ref": "TEST-close-fast",
                "timestamp": "2026-12-01T12:00:00Z",
                "installation_id": "TEST",
                "session_id": "TEST",
                "request_id": "TEST-req",
            }
        )
        time.sleep(0.03)
        started = time.monotonic()
        writer.close(timeout=0.2)
        elapsed = time.monotonic() - started
        assert elapsed < 0.7
    finally:
        release.set()
        blocker.join(2.0)


def test_consolidate_record_rejections_retains_all_over_16_in_single_attempt(tmp_path):
    """single consolidation attempt with >16 rejections keeps every detail row."""
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    receipt = core.record_event(ctx, source_event(content="TEST rejection detail work row."), scope_id="TEST-scope")
    src = receipt.event_refs[0]
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        work_id = conn.execute("SELECT work_id FROM work_items WHERE work_type='consolidate' LIMIT 1").fetchone()[0]
        fence = ConsolidationWorkFence(
            work_id=work_id,
            lease_token=1,
            lease_owner="TEST",
            subject_ref=src.ref,
            subject_revision=src.revision,
            dependencies=DerivationFence(
                sources={},
                claims={},
                episode=None,
                references={},
                memory_epoch=1,
                scope_id="TEST-scope",
                source_mark=0,
                claim_mark=0,
            ),
            allowed_source_refs=frozenset({src.ref}),
        )
        rejected = [RejectedProposal(stage="claim", code="DERIVATION_INVALID", field=f"f_{i}") for i in range(20)]
        consolidate._record_rejections(tx, fence, rejected, "2026-12-01T00:00:00Z")
        count = conn.execute("SELECT count(*) FROM work_error_details WHERE work_id=?", (work_id,)).fetchone()[0]
    assert count == 20
    core.recall_diagnostics.close()


def test_subscription_ledger_and_budget_cli_support_include_abandoned(tmp_path, capsys):
    """SubscriptionBudgetLedger and budget CLI honor --include-abandoned opt-in."""
    ledger_path = tmp_path / "sub-budget.sqlite3"
    policy = SubscriptionBudgetPolicy()
    account = SubscriptionBudgetLedger(ledger_path, policy)
    today = datetime.now(UTC).date().isoformat()
    now_ns = int(datetime.now(UTC).timestamp() * 1_000_000_000)
    old_ns = now_ns - 3600 * 1_000_000_000
    cutoff_ns = now_ns - 600 * 1_000_000_000
    with closing(sqlite3.connect(ledger_path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS codex_subscription_requests ("
            "id INTEGER PRIMARY KEY, day TEXT NOT NULL, model TEXT NOT NULL,"
            "reserved_input INTEGER NOT NULL, reserved_output INTEGER NOT NULL,"
            "actual_input INTEGER, actual_output INTEGER, status TEXT NOT NULL,"
            "meter_breach INTEGER NOT NULL DEFAULT 0, started_ns INTEGER NOT NULL)"
        )
        db.execute(
            "INSERT INTO codex_subscription_requests(day,model,reserved_input,reserved_output,status,started_ns) "
            "VALUES(?, 'codex', 1000, 500, 'reserved_before_spawn', ?)",
            (today, old_ns),
        )
        db.commit()
    assert account.release_unknown_reservations(before_ns=cutoff_ns, apply=False)["totals"]["requests"] == 0
    released = account.release_unknown_reservations(before_ns=cutoff_ns, apply=True, include_abandoned=True)
    assert released["totals"]["requests"] == 1

    # Also verify CLI parses --include-abandoned cleanly (returns structured error JSON on missing config).
    rc = budget_cli.main(
        ["--config", str(tmp_path / "missing.json"), "--before", "2099-01-01T00:00:00Z", "--include-abandoned"]
    )
    assert rc == 2
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["status"] == "error"


def test_worker_refusal_field_sanitizes_unsafe_or_secret_error_type():
    """_refusal_field rejects malformed or secret-like error_type values."""
    assert _refusal_field(AuxiliaryModelError("rate_limited")) == "rate_limited"
    assert _refusal_field(AuxiliaryModelError("http_status", detail="429")) == "http_status_429"
    assert _refusal_field(AuxiliaryModelError("bad type with spaces")) is None
    assert _refusal_field(AuxiliaryModelError("api_key=sk-1234567890abcdefghijklmnop")) is None
    assert _refusal_field(AuxiliaryModelError("x" * 65)) is None


def test_capture_staging_purge_matching_removes_fresh_tmp_files(tmp_path):
    """purge_matching immediately removes fresh .tmp files under staging.lock."""
    storedir = tmp_path / "store"
    storedir.mkdir()
    stage_dir = storedir / staging.STAGING_DIRECTORY
    stage_dir.mkdir()
    fresh_tmp = stage_dir / ".sr.freshpurge.tmp"
    fresh_tmp.write_bytes(b"partial-forgotten-text")
    assert staging.purge_matching(storedir, frozenset({"TEST-scope"}), None, None, lambda _p: True) == 0
    assert not fresh_tmp.exists()


def test_doctor_check_storage_fourth_fallback_skips_queue_age(tmp_path, monkeypatch):
    """doctor falls back to include_queue_age=False when status_sources still times out."""
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST doctor queue_age fallback."), scope_id="TEST-scope")
    core.recall_diagnostics.close()

    real_status = Transaction.status

    def slow_queue_age(
        self,
        *,
        include_all_projects=False,
        include_admission=False,
        include_queue_age=True,
        include_source_count=True,
    ):
        if include_admission or include_source_count or include_queue_age:
            raise sqlite3.OperationalError("interrupted")
        return real_status(
            self,
            include_all_projects=include_all_projects,
            include_admission=include_admission,
            include_queue_age=include_queue_age,
            include_source_count=include_source_count,
        )

    monkeypatch.setattr(Transaction, "status", slow_queue_age)
    report = DoctorReport(host="codex", status="ok")
    assert doctor_store.check_storage(report, binding, binding.data_directory) is True
    assert report.pending_work is not None and report.pending_work >= 1
    assert any(
        check.get("name") == "storage_diagnostics_budget" and "status_queue_age" in check.get("detail", "")
        for check in report.checks
    )


def test_ledger_reconcile_stops_on_mid_page_bind_access_denied_and_already_held_error(tmp_path, monkeypatch):
    """mid-page _bind_entry ACCESS_DENIED and _already_held errors do not spin as ready."""
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    now = "2026-12-01T12:00:00Z"
    project = str(tmp_path / "project")
    other_dir = str(tmp_path / "forbidden")

    # Case A: line 1 persists (capture_durability='persisted'), line 2 switches cwd and hits ACCESS_DENIED.
    rec_a = tmp_path / "rollout-bind-deny.jsonl"
    rows_a = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-bind", "cwd": project}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST line one ok"}],
            },
        },
        {"type": "turn_context", "timestamp": now, "payload": {"cwd": other_dir}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST line two denied"}],
            },
        },
    ]
    rec_a.write_text("".join(json.dumps(r) + "\n" for r in rows_a), encoding="utf-8", newline="\n")
    real_audience_of = CodexHookHandler.audience_of

    def deny_other_cwd(self, payload):
        if payload.get("cwd") == other_dir:
            return None
        return real_audience_of(self, payload)

    monkeypatch.setattr(CodexHookHandler, "audience_of", deny_other_cwd)
    state_a = ledger._reconcile(cfg, rec_a, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state_a == "stopped"
    saved_a = json.loads(transcript.Cursor(cfg.data_directory, "TEST-bind", rec_a).path.read_text("utf-8"))
    assert saved_a["last_error_code"] == "ACCESS_DENIED"
    assert saved_a["offset"] > 0

    # Case B: _already_held raises STORAGE_UNAVAILABLE (capture_stage still None) -> defers rather than spinning.
    monkeypatch.setattr(CodexHookHandler, "audience_of", real_audience_of)
    rec_b = tmp_path / "rollout-held-err.jsonl"
    rows_b = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-held", "cwd": project}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST held check unavailable"}],
            },
        },
    ]
    rec_b.write_text("".join(json.dumps(r) + "\n" for r in rows_b), encoding="utf-8", newline="\n")
    monkeypatch.setattr(
        MemoryCore,
        "said_in_session",
        lambda *a, **k: (_ for _ in ()).throw(ContractError("STORAGE_UNAVAILABLE")),
    )
    state_b = ledger._reconcile(cfg, rec_b, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state_b == "deferred"
    saved_b = json.loads(transcript.Cursor(cfg.data_directory, "TEST-held", rec_b).path.read_text("utf-8"))
    assert isinstance(saved_b["last_error_code"], str) and "STORAGE_UNAVAILABLE" in saved_b["last_error_code"]


def test_recall_channels_lexical_fallback_timeout_records_collect_deadline_not_sqlite_error(tmp_path):
    """lexical TimeoutError maps to deadline_exceeded_collect, never sqlite_candidate_error."""
    from scope_recall.core.recall_channels import ChannelBudget

    binding = _binding(tmp_path)
    now_mono = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now_mono[0], utc_now=lambda: "2026-12-01T12:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx = _ctx(binding)
    search_ctx = SearchContext(
        "TEST fallback timeout",
        "auto",
        None,
        (),
        SearchLimits(),
        100.5,
        "2026-12-01T12:00:00Z",
        ctx,
    )
    gaps: list[str] = []
    raw: list = []

    def raise_lexical_timeout(tx, context, *, limit):
        now_mono[0] = 101.0
        raise TimeoutError("lexical fallback deadline exhausted")

    core.recall_pipeline.storage_reader = SimpleNamespace(
        exact=lambda tx, context, *, limit: (),
        lexical=raise_lexical_timeout,
        recent=lambda tx, context, *, limit: (),
        claims=None,
    )
    with core.storage.read(ctx) as tx:
        exhausted = core.recall_pipeline._collect_sql(tx, search_ctx, gaps, raw, ChannelBudget(search_ctx.limits))
    assert exhausted is True
    assert "deadline_exceeded_collect" in gaps
    assert not any(gap.startswith("sqlite_candidate_error") for gap in gaps)
    core.recall_diagnostics.close()


# --- Lexical, handler, and recall-log regression coverage --------------------


def test_recall_lexical_before_cutoff_catches_fallback_timeout_without_emptying_result(tmp_path):
    """_lexical_before_cutoff catches TimeoutError from _run_lexical_with_fallback."""
    binding = _binding(tmp_path)
    clock = SimpleNamespace(monotonic=lambda: 100.0, utc_now=lambda: "2026-12-01T12:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx = _ctx(binding)
    assert core.recall_pipeline.storage_reader._remaining(SimpleNamespace()) == float("inf")
    working = SearchContext(
        "TEST join query",
        "auto",
        None,
        (),
        SearchLimits(),
        100.5,
        "2026-12-01T12:00:00Z",
        ctx,
    )
    core.recall_pipeline.storage_reader.lexical = lambda *a, **k: (_ for _ in ()).throw(
        TimeoutError("lexical fallback deadline exhausted")
    )
    gaps: list[str] = []
    with core.storage.read(ctx) as tx:
        result = core.recall_pipeline._lexical_before_cutoff(tx, working, gaps, "deadline_exceeded_join", limit=8)
    assert result == ()
    assert gaps == ["deadline_exceeded_join"]
    core.recall_diagnostics.close()


def test_handler_from_config_path_owns_core_and_retires_unjoined_diagnostics(tmp_path):
    """factory-constructed handlers own core and retire slow-closing diagnostics."""
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    handler = CodexHookHandler.from_config_path(str(cfg.config_path))
    assert handler._owned_core is handler.core
    closed_calls: list[float] = []
    old_core = SimpleNamespace(
        recall_diagnostics=SimpleNamespace(close=lambda timeout=1.0: closed_calls.append(timeout) or (timeout >= 1.0))
    )
    handler._retired_cores.append(old_core)
    handler.close()
    assert handler._owned_core is None
    assert handler._retired_cores == []
    assert handler.core.recall_diagnostics.writer.closed is True
    assert closed_calls == [1.0]


def test_recall_log_writer_close_still_retries_brief_contention_within_flush_budget(tmp_path):
    """close(timeout=1.5) still lets transient lock retry succeed before flush expires."""
    path = tmp_path / "recall.sqlite3"
    store = RecallLogStore(path)
    writer = RecallLogWriter(store)
    held = threading.Event()

    def hold_lock():
        with advisory_file_lock(path.with_suffix(".write.lock"), timeout_seconds=1.0):
            held.set()
            time.sleep(0.10)

    blocker = threading.Thread(target=hold_lock)
    blocker.start()
    try:
        assert held.wait(2.0)
        writer.submit(
            {
                "ref": "TEST-close-retry-ok",
                "timestamp": "2026-12-01T12:00:00Z",
                "installation_id": "TEST",
                "session_id": "TEST",
                "request_id": "TEST-req",
            }
        )
        assert writer.close(timeout=1.5) is True
    finally:
        blocker.join(2.0)
    assert writer.write_failures == 0
    assert writer.written == 1
    assert any(row["ref"] == "TEST-close-retry-ok" for row in store.list())


def test_ledger_reconcile_preserves_backoff_on_tight_budget_and_defers_sqlite_error(tmp_path, monkeypatch):
    """tight budget preserves prior deferral; OperationalError defers instead of spinning."""
    cfg, init_core = install_codex_scope_recall(tmp_path / "codex-home", project_root=tmp_path / "project")
    init_core.recall_diagnostics.close()
    now = "2026-12-01T12:00:00Z"
    project = str(tmp_path / "project")
    rec = tmp_path / "rollout-tight.jsonl"
    rows = [
        {"type": "session_meta", "timestamp": now, "payload": {"id": "TEST-tight", "cwd": project}},
        {
            "type": "response_item",
            "timestamp": now,
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "TEST tight budget row"}],
            },
        },
    ]
    rec.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    cursor = transcript.Cursor(cfg.data_directory, "TEST-tight", rec)
    prior_code = "DEFERRED|4.3.1.dev0|2020-01-01T00:00:00Z|3|replay|STORAGE_UNAVAILABLE"
    cursor.save(0)
    cursor.save_state(last_error_code=prior_code, size=rec.stat().st_size)

    # Tight budget (< _RECORD_CAPTURE_MIN_S) returns ready without wiping prior backoff state.
    assert ledger._reconcile(cfg, rec, "2026-12-01T00:00:00Z", time.monotonic() + 0.2) == "ready"
    saved = json.loads(cursor.path.read_text(encoding="utf-8"))
    assert saved["last_error_code"] == prior_code

    # Non-ContractError sqlite3.OperationalError in _already_held maps to retryable deferral, not spinning ready.
    monkeypatch.setattr(
        MemoryCore,
        "said_in_session",
        lambda *a, **k: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")),
    )
    state = ledger._reconcile(cfg, rec, "2026-12-01T00:00:00Z", time.monotonic() + 10.0)
    assert state == "deferred"
    saved_after = json.loads(cursor.path.read_text(encoding="utf-8"))
    assert "STORAGE_UNAVAILABLE" in str(saved_after["last_error_code"])


def test_worker_upkeep_protects_consolidate_over_embed_and_reports_starved_after_upkeep(tmp_path, monkeypatch):
    """upkeep protects ready consolidate even when embed is configured & reports starved."""
    binding = _binding(tmp_path)
    now_mono = [100.0]
    clock = SimpleNamespace(monotonic=lambda: now_mono[0], utc_now=lambda: "2026-12-01T12:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx = _ctx(binding)
    core.record_event(ctx, source_event(content="TEST consolidate-only ready row."), scope_id="TEST-scope")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("DELETE FROM work_items WHERE work_type='embed'")
        ready = tx.work.ready_work_types(now=clock.utc_now(), kinds=frozenset({"embed", "consolidate"}))
    assert ready == frozenset({"consolidate"})

    seen_budgets: list[float] = []

    def spy_briefs(_storage, _clock, _ctx, _started, budget):
        seen_budgets.append(budget)

    monkeypatch.setattr(worker, "_refresh_briefs", spy_briefs)
    embed_port = SimpleNamespace(prepare_source=lambda *a, **k: [0.1] * 8, publish_source=lambda *a, **k: None)
    consolidate_port = SimpleNamespace(consolidate=lambda *a, **k: None)
    cfg = worker.WorkerConfig(
        owner_id="TEST-worker",
        max_items=4,
        request_seconds=2.0,
        model_request_seconds=8.0,
    )
    try:
        # budget=14.0 sits inside old +2.0 cliff (13.0 < 14.0 <= 15.0); upkeep_floor must be 13.0 -> upkeep_budget=1.0.
        upkeep_floor, upkeep_budget = worker._run_pass_upkeep(
            core.storage,
            clock,
            ctx,
            cfg,
            {"consolidate": consolidate_port, "embed": embed_port, "evaluate_candidate": None},
            worker._request_reserves(
                cfg, {"consolidate": consolidate_port, "embed": embed_port, "evaluate_candidate": None}
            ),
            (100.0, 14.0),
        )
        assert upkeep_floor == pytest.approx(13.0)
        assert upkeep_budget == pytest.approx(1.0)
        assert seen_budgets == [pytest.approx(1.0)]

        # If upkeep exhausts the entire pass budget while work is ready, budget_starved must report True.
        def exhaust_pass(*args, **kwargs):
            now_mono[0] = 200.0

        monkeypatch.setattr(worker, "_refresh_briefs", exhaust_pass)
        receipt = worker.drain_worker(
            core.storage,
            clock,
            ctx,
            config=cfg,
            consolidation=consolidate_port,
            embed=embed_port,
            remaining_seconds=14.0,
        )
        assert receipt.processed == 0
        assert receipt.budget_starved is True
    finally:
        core.recall_diagnostics.close()


def test_cross_thread_pending_close_and_leased_connection_retry_releases_lease(tmp_path):
    """_LeasedTruthConnection retry skips super().close() & cross-thread __pending_close never leaks lease."""
    from scope_recall.core.truth_connection import _LeasedTruthConnection

    with _open_core(tmp_path) as (core, ctx, binding):
        # 1. Cross-thread __pending_close cleanup on shared SQLiteStorage must succeed without ProgrammingError.
        conn_holder: list[sqlite3.Connection] = []

        def open_on_worker():
            raw = core.storage._open("ro", remaining_seconds=1.0)
            conn_holder.append(raw)

        t = threading.Thread(target=open_on_worker)
        t.start()
        t.join(timeout=5.0)
        assert len(conn_holder) == 1
        # Closing worker's connection via main-thread __pending_close path must NOT raise ProgrammingError.
        core.storage._SQLiteStorage__pending_close.append(conn_holder[0])
        with core.storage.read(ctx) as tx:
            assert tx._check().execute("SELECT 1").fetchone()[0] == 1
            # Active Transaction must fail closed when touched from a different thread.
            cross_err: list[BaseException] = []

            def touch_tx():
                try:
                    tx._check()
                except BaseException as exc:  # noqa: BLE001
                    cross_err.append(exc)

            ct = threading.Thread(target=touch_tx)
            ct.start()
            ct.join(timeout=5.0)
            assert cross_err and isinstance(cross_err[0], ContractError)
        assert core.storage._SQLiteStorage__pending_close == []

        # 2. _LeasedTruthConnection: if first lease.release() fails after SQLite close, retry releases lease cleanly.
        released = [0]

        class FlakyLease:
            def __init__(self) -> None:
                self.acquired = True

            def release(self):
                released[0] += 1
                if released[0] == 1:
                    raise OSError("transient lock release error")
                self.acquired = False

        db_path = tmp_path / "leased-retry.sqlite3"
        leased = sqlite3.connect(str(db_path), factory=_LeasedTruthConnection, check_same_thread=False)
        leased._truth_writer_lease = FlakyLease()
        with pytest.raises(OSError, match="transient lock release error"):
            leased.close()
        assert leased._sqlite_closed is True
        err: list[BaseException] = []

        def retry_close():
            try:
                leased.close()
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)

        t2 = threading.Thread(target=retry_close)
        t2.start()
        t2.join(timeout=5.0)
        assert not err, err
        assert released[0] == 2
        assert leased._truth_writer_lease is None


def test_multipage_summary_defers_embed_until_complete_and_retries_while_waiting(tmp_path):
    """Summary Embed: incomplete summary group skips premature embed, retries waiting, enqueues on complete."""
    from scope_recall.core import summary_parts, worker_projection

    with _open_core(tmp_path) as (core, ctx, binding):
        r1 = core.record_event(
            ctx,
            source_event(content="TEST turn 1 summary source.", source_event_key="TEST-ms-1"),
            scope_id="TEST-scope",
        )
        r2 = core.record_event(
            ctx,
            source_event(content="TEST turn 2 summary source.", source_event_key="TEST-ms-2"),
            scope_id="TEST-scope",
        )
        s1_ref, s2_ref = r1.event_refs[0].ref, r2.event_refs[0].ref
        now = "2026-12-29T12:00:00Z"
        manifest = [
            {"ref": s1_ref, "revision": 1, "total": 10},
            {"ref": s2_ref, "revision": 1, "total": 10},
        ]
        group_key = "grp-multi-1"
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute(
                "INSERT INTO summary_groups(group_key,kind,subject_ref,scope_id,project_id,branch_id,entry_id,"
                "last_activity,closed,generation,manifest_json,state,covered_units,total_units,next_offset,signature) "
                "VALUES(?,?,?,?,?,?,?,?,0,1,?,'pending',0,20,0,'sig')",
                (
                    group_key,
                    "session",
                    "TEST-session",
                    "TEST-scope",
                    None,
                    None,
                    "TEST-agent",
                    now,
                    json.dumps(manifest),
                ),
            )
            p0_payload = {
                "kind": "fact",
                "subject": f"summary:{group_key}:0",
                "predicate": "summary",
                "value_text": "Part 0 summary text",
                "conditions": [],
                "statement_kind": "assertion",
                "valid_from": None,
                "valid_to": None,
                "evidence_spans": [{"source_ref": s1_ref, "source_revision": 1, "quote": "turn 1"}],
            }
            c0_pending = tx.claims.append(
                "TEST-scope",
                p0_payload,
                Qualification("proposed", "derived_summary", "summary_pending"),
                recorded_at=now,
            )
            conn.execute(
                "INSERT INTO summary_parts(group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,"
                "dependencies_json) VALUES(?,1,0,?,?,?,'[]')",
                (group_key, c0_pending.ref, c0_pending.revision, json.dumps([[s1_ref, 1, 0, 10, 10]])),
            )
            c0 = tx.claims.append(
                "TEST-scope",
                p0_payload,
                Qualification("active", "derived_summary", "grounded_session_summary"),
                previous=c0_pending,
                recorded_at=now,
            )
            conn.execute(
                "UPDATE summary_parts SET claim_revision=? WHERE group_key=? AND generation=1 AND ordinal=0",
                (c0.revision, group_key),
            )
            premature = conn.execute(
                "SELECT state FROM work_items WHERE work_type='embed' AND subject_ref=?", (c0.ref,)
            ).fetchall()
            assert premature == []
            assert worker_projection._summary_group_transient(tx, c0.ref, c0.revision) is True

            p1_payload = {
                **p0_payload,
                "subject": f"summary:{group_key}:1",
                "value_text": "Part 1 summary text",
                "evidence_spans": [{"source_ref": s2_ref, "source_revision": 1, "quote": "turn 2"}],
            }
            c1_pending = tx.claims.append(
                "TEST-scope",
                p1_payload,
                Qualification("proposed", "derived_summary", "summary_pending"),
                recorded_at=now,
            )
            conn.execute(
                "INSERT INTO summary_parts(group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,"
                "dependencies_json) VALUES(?,1,1,?,?,?,'[]')",
                (group_key, c1_pending.ref, c1_pending.revision, json.dumps([[s2_ref, 1, 0, 10, 10]])),
            )
            c1 = tx.claims.append(
                "TEST-scope",
                p1_payload,
                Qualification("active", "derived_summary", "grounded_session_summary"),
                previous=c1_pending,
                recorded_at=now,
            )
            conn.execute(
                "UPDATE summary_parts SET claim_revision=? WHERE group_key=? AND generation=1 AND ordinal=1",
                (c1.revision, group_key),
            )
            conn.execute(
                "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                "VALUES('embed',?,?,?,'obsolete',?)",
                (c0.ref, c0.revision, "TEST-scope", now),
            )
            # Pass raw sqlite3.Row with now=None (exact worker_summaries.py call pattern).
            group_row = conn.execute("SELECT * FROM summary_groups WHERE group_key=?", (group_key,)).fetchone()
            updated = summary_parts.update_progress(tx, group_row)
            assert updated["state"] == "complete"
            jobs = {
                row[0]: row[1]
                for row in conn.execute(
                    "SELECT subject_ref, state FROM work_items WHERE work_type='embed' AND subject_ref IN (?,?)",
                    (c0.ref, c1.ref),
                ).fetchall()
            }
            assert jobs == {c0.ref: "pending", c1.ref: "pending"}
            assert worker_projection._summary_group_transient(tx, c0.ref, c0.revision) is False


def test_delete_rollback_preserves_staging_and_purge_survives_transient_oserror(tmp_path, monkeypatch):
    """Staging Safety: after_commit never purges staging on rolled-back tx, and purge_matching keeps locked files."""
    with _open_core(tmp_path) as (core, ctx, binding):
        db = binding.data_directory / "memory.sqlite3"
        body = {"context": {"project_id": None, "branch_id": None}, "entry_state_version": 1}
        assert staging.keep(binding.data_directory, db, "TEST-scope", "tok-rollback", body) is True
        stage_dir = binding.data_directory / staging.STAGING_DIRECTORY
        assert len(list(stage_dir.glob("*.json"))) == 1

        with pytest.raises(RuntimeError, match="abort_before_commit"):
            with core.storage.write(ctx) as tx:
                tx.after_commit(lambda: staging.clear_all(binding.data_directory))
                raise RuntimeError("abort_before_commit")
        assert len(list(stage_dir.glob("*.json"))) == 1

        # Savepoint rollback must also drop after_commit callbacks registered inside the rolled-back savepoint.
        with core.storage.write(ctx) as tx:
            with pytest.raises(RuntimeError, match="abort_savepoint"):
                with tx.savepoint():
                    tx.after_commit(lambda: staging.clear_all(binding.data_directory))
                    raise RuntimeError("abort_savepoint")
        assert len(list(stage_dir.glob("*.json"))) == 1

        real_read = Path.read_bytes

        def flaky_read(self):
            if self.parent == stage_dir and self.suffix == ".json":
                raise PermissionError("transient Windows sharing violation")
            return real_read(self)

        monkeypatch.setattr(Path, "read_bytes", flaky_read)
        assert staging.purge_matching(binding.data_directory, frozenset({"OTHER"}), None, None, lambda _b: True) == 0
        monkeypatch.setattr(Path, "read_bytes", real_read)
        assert len(list(stage_dir.glob("*.json"))) == 1


def test_backup_releases_exclusive_lock_before_archive_cleans_partial_and_retries_closed_wal(tmp_path, monkeypatch):
    """Backup: closed WAL converts error, backup_sqlite cleans partial dst, archive runs unlocked."""
    from scope_recall.core import backup_primitives
    from scope_recall.runtime import backup_bundle

    # 1. backup_sqlite cleans up newly created destination on failure.
    src = tmp_path / "src.sqlite3"
    dst = tmp_path / "dst.sqlite3"
    with closing(sqlite3.connect(src)) as db:
        db.execute("CREATE TABLE t(x INT)")
        db.commit()

    class FailingBackupConn(sqlite3.Connection):
        def backup(self, target, *args, **kwargs):
            raise sqlite3.OperationalError("simulated disk full")

    real_connect = backup_primitives.sqlite3.connect

    def inject_fail(*args, **kwargs):
        if kwargs.get("uri") and "mode=ro" in str(args[0]):
            kwargs["factory"] = FailingBackupConn
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(backup_primitives.sqlite3, "connect", inject_fail)
    with pytest.raises(sqlite3.OperationalError, match="simulated disk full"):
        backup_primitives.backup_sqlite(src, dst)
    monkeypatch.setattr(backup_primitives.sqlite3, "connect", real_connect)
    assert not dst.exists()

    # 2. readonly_sqlite converts DatabaseError when closed WAL sidecars changed mid-read into _ClosedWalChangedError.
    wal_db = tmp_path / "wal.sqlite3"
    with closing(sqlite3.connect(wal_db)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE t(x INT)")
        db.commit()
    hdr = b"SQLite format 3\x00\x10\x00\x02\x02"
    stamps = iter([(1, 1, 100, 100, 100, hdr), (1, 1, 200, 200, 200, hdr)])
    real_stamp = backup_primitives._sqlite_header_stamp
    real_sidecars = backup_primitives._sqlite_sidecars_present
    monkeypatch.setattr(backup_primitives, "_sqlite_header_stamp", lambda _p: next(stamps))
    monkeypatch.setattr(backup_primitives, "_sqlite_sidecars_present", lambda _p: False)
    try:
        with pytest.raises(backup_primitives._ClosedWalChangedError):
            with backup_primitives.readonly_sqlite(wal_db, immutable_when_closed=True):
                raise sqlite3.DatabaseError("database disk image is malformed")
    finally:
        monkeypatch.setattr(backup_primitives, "_sqlite_header_stamp", real_stamp)
        monkeypatch.setattr(backup_primitives, "_sqlite_sidecars_present", real_sidecars)

    # 3. _write_archive runs OUTSIDE exclusive_store so writers can commit during zip/fsync/copy.
    binding = _binding(tmp_path / "bundle-store")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    bundle_ctx = _ctx(binding)
    wrote_during_archive: list[bool] = []
    real_write_archive = backup_bundle._write_archive

    def spy_write_archive(*args, **kwargs):
        with core.storage.write(bundle_ctx) as tx:
            tx._check(write=True).execute("SELECT 1").fetchone()
            wrote_during_archive.append(True)
        return real_write_archive(*args, **kwargs)

    monkeypatch.setattr(backup_bundle, "_write_archive", spy_write_archive)
    out_zip = tmp_path / "out.zip"
    try:
        backup_bundle.create_backup_bundle(binding=binding, output=out_zip)
    finally:
        core.recall_diagnostics.close()
    assert out_zip.is_file()
    assert wrote_during_archive == [True]


def test_adapters_oversize_head_line_endpoint_lock_and_ledger_retry(tmp_path, monkeypatch):
    """Oversize line head drain, endpoint credentials lock split, and locked atomic ledger retry."""

    # 1. transcript.read drains oversize head line cleanly when limit is small without stalling!
    monkeypatch.setattr(transcript, "_MAX_JSONL_LINE_BYTES", 1024)
    monkeypatch.setattr(transcript, "_MAX_OVERSIZE_HEAD_LINE_DRAIN", 65536)
    rec = tmp_path / "oversize.jsonl"
    big = (
        json.dumps(
            {
                "type": "user",
                "origin": {"kind": "human"},
                "timestamp": "2026-12-29T12:00:00Z",
                "message": {"role": "user", "content": "x" * 10000},
                "uuid": "u-big",
            }
        )
        + "\n"
    )
    ok = (
        json.dumps(
            {
                "type": "user",
                "origin": {"kind": "human"},
                "timestamp": "2026-12-29T12:01:00Z",
                "message": {"role": "user", "content": "TEST after huge"},
                "uuid": "u-ok",
            }
        )
        + "\n"
    )
    rec.write_bytes(big.encode("utf-8") + ok.encode("utf-8"))
    page = transcript.read(rec, 0, limit=2048)
    assert page and page[0][0] == len(big.encode("utf-8")) and page[0][1] is None
    page2 = transcript.read(rec, page[0][0], limit=2048)
    assert any(entry is not None and entry.text == "TEST after huge" for _end, entry in page2)

    # 2. HookEndpoint._refresh_credentials uses _credentials_lock so holding it NEVER blocks self.lock (/hello).
    ep = object.__new__(local_endpoint.HookEndpoint)
    ep.lock = threading.Lock()
    ep._credentials_lock = threading.Lock()
    ep.inflight = {}
    ep.resident = True
    ep.binding = None
    ep._watched = ()
    ep._env_seen = None
    ep._env_loaded = {}
    entered = threading.Event()
    release = threading.Event()
    ep._credentials = lambda: (entered.set(), release.wait(2.0), {})[2]
    ep._env_stamp = lambda: ("changed",)
    t = threading.Thread(target=ep._refresh_credentials)
    t.start()
    try:
        assert entered.wait(2.0)
        t0 = time.monotonic()
        assert ep._globally_stuck() is False
        assert time.monotonic() - t0 < 0.2
    finally:
        release.set()
        t.join(timeout=2.0)

    # 3. ledger.retry_given_up uses transcript-replay.lock and atomic_write.
    binding = _binding(tmp_path / "ledger-retry")
    tdir = binding.data_directory / "scope-recall" / "transcripts"
    tdir.mkdir(parents=True)
    cp = tdir / "abc.json"
    cp.write_text(json.dumps({"offset": 0, "head": "h", "last_error_code": "ACCESS_DENIED"}), encoding="utf-8")
    assert ledger.retry_given_up(binding, limit=10, dry_run=False) == {"given_up": 1, "reopened": 1}
    assert (binding.data_directory / "scope-recall" / "transcript-replay.lock").exists()
    assert json.loads(cp.read_text(encoding="utf-8"))["last_error_code"] is None


def test_adapters_native_load_retry_and_hermes_schema_negotiation(tmp_path, monkeypatch):
    """native_binding._load retries transient PermissionError and RemoteHermesProvider negotiates schemas."""
    from scope_recall.adapters.clients import native_binding
    from scope_recall.adapters.hermes.remote import RemoteHermesProvider

    nb_file = tmp_path / "native-state.json"
    nb_file.write_text(json.dumps({"generation": "gen-1"}), encoding="utf-8")
    real_read_text = Path.read_text
    calls = [0]

    def flaky_text(self, *args, **kwargs):
        if self == nb_file and calls[0] < 2:
            calls[0] += 1
            raise PermissionError("simulated os.replace lock")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky_text)
    assert native_binding._load(nb_file) == {"generation": "gen-1"}
    monkeypatch.setattr(Path, "read_text", real_read_text)

    older_remote = {
        "recall": {
            "type": "object",
            "properties": {
                "protocol_version": {"type": "string"},
                "query": {"type": "string"},
                "mode": {
                    "anyOf": [
                        {"enum": ["auto", "current", "history", "as_of", "method"], "type": "string"},
                        {"type": "null"},
                    ]
                },
            },
        },
        "status": {"type": "object", "properties": {"protocol_version": {"type": "string"}}},
    }
    monkeypatch.setattr(remote_client, "hermes_tool_schemas", lambda _cfg: older_remote)
    prov = RemoteHermesProvider(
        {"host": "hermes", "url": "http://127.0.0.1:9", "token_file": tmp_path / "tok", "config": tmp_path / "c.json"}
    )
    prov._initialized = True
    negotiated = {row["name"]: row for row in prov.get_tool_schemas()}
    assert set(negotiated) == {"recall", "status"}
    recall_props = negotiated["recall"]["parameters"]["properties"]
    assert "since" not in recall_props and "until" not in recall_props
    assert "overview" not in recall_props["mode"]["enum"]
    assert "current" in recall_props["mode"]["enum"]

    # Unreachable remote server backs off (negative cache) instead of re-probing synchronously on every call.
    probes = [0]
    monkeypatch.setattr(
        remote_client, "hermes_tool_schemas", lambda _cfg: (probes.__setitem__(0, probes[0] + 1), None)[1]
    )
    prov2 = RemoteHermesProvider(
        {"host": "hermes", "url": "http://127.0.0.1:9", "token_file": tmp_path / "tok", "config": tmp_path / "c.json"}
    )
    prov2._initialized = True
    prov2.get_tool_schemas()
    prov2.get_tool_schemas()
    assert probes == [1]


def test_verify_withdraws_packet_on_snapshot1_to_snapshot2_suppression(tmp_path):
    """suppression between Snapshot 1 (retrieval) and Snapshot 2 (_verify) must withdraw the release."""

    from tests.v11_support import recall_request

    with _open_core(tmp_path) as (core, ctx, binding):
        saved = core.record_event(
            ctx,
            source_event(content="TEST-toctou 关键密钥路线说明", source_event_key="TEST-toctou"),
            scope_id="TEST-scope",
        )
        ref = saved.event_refs[0].ref
        req = recall_request(query="关键密钥路线说明", mode="current", request_id="TEST-toctou-req")
        result = core.recall(ctx, req, deadline_seconds=5.0)
        assert any(item.ref == ref for item in result.items)
        # Concurrent forget(mode="suppress") between Snapshot 1 and Snapshot 2 with NO private_mode active.
        core.record_event(
            ctx,
            source_event(content=f"不要主动提 {ref}", source_event_key="TEST-toctou-proof"),
            scope_id="TEST-scope",
        )
        core.forget(
            ctx,
            {
                "protocol_version": "1.1",
                "target_refs": [ref],
                "mode": "suppress",
                "expected_revisions": {ref: 1},
            },
            remaining_seconds=5.0,
        )
        search = SearchContext.from_request(req, ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 5.0)
        packet = compile_recall_packet(search, result, core.storage, clock=core.clock)
        assert packet["items"] == []
        assert "epoch_changed" in packet["gaps"]


def test_as_of_submillisecond_and_non_julianday_timestamps_stay_exact_and_safe(tmp_path):
    """sub-ms as_of never drops rev 1; +0800 offset & malformed occurred_at never crash or misfire."""
    from scope_recall.core.retrieval import CandidateRef, CollectionQuery, SearchContext

    from tests.v11_support import recall_request

    with _open_core(tmp_path) as (core, ctx, binding):
        r1 = core.record_event(
            ctx,
            source_event(
                content="TEST subms rev1",
                source_event_key="TEST-subms",
                source_revision=1,
                occurred_at="2026-03-01T12:00:00.000000Z",
            ),
            scope_id="TEST-scope",
        )
        core.record_event(
            ctx,
            source_event(
                content="TEST subms rev2",
                source_event_key="TEST-subms",
                source_revision=2,
                occurred_at="2026-03-01T12:00:00.000200Z",
            ),
            scope_id="TEST-scope",
        )
        # Compact +0800 offset (SQLite julianday returns NULL) and malformed naive string in rev 2.
        r_tz = core.record_event(
            ctx,
            source_event(
                content="TEST tz rev1",
                source_event_key="TEST-tz",
                source_revision=1,
                occurred_at="2026-03-01T03:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        core.record_event(
            ctx,
            source_event(
                content="TEST tz rev2",
                source_event_key="TEST-tz",
                source_revision=2,
                occurred_at="2026-03-01T03:30:00Z",
            ),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "UPDATE source_events SET occurred_at='2026-03-01T11:30:00+0800' "
                "WHERE source_group_key=("
                "SELECT source_group_key FROM source_events WHERE event_id=? AND source_revision=1"
                ") AND source_revision=2",
                (r_tz.event_refs[0].ref,),
            )
        r_bad = core.record_event(
            ctx,
            source_event(
                content="TEST bad ts rev1",
                source_event_key="TEST-bad-ts",
                source_revision=1,
                occurred_at="2026-03-01T01:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        core.record_event(
            ctx,
            source_event(
                content="TEST bad ts rev2",
                source_event_key="TEST-bad-ts",
                source_revision=2,
                occurred_at="2026-03-01T02:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "UPDATE source_events SET occurred_at='2026-03-01 02:00:00' "
                "WHERE source_group_key=("
                "SELECT source_group_key FROM source_events WHERE event_id=? AND source_revision=1"
                ") AND source_revision=2",
                (r_bad.event_refs[0].ref,),
            )
        req = recall_request(
            query="TEST", mode="as_of", as_of="2026-03-01T12:00:00.000100Z", request_id="TEST-as-of-subms"
        )
        search = SearchContext.from_request(req, ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 5.0)
        reader = RetrievalStorage(clock=core.clock)
        with core.storage.read(ctx) as tx:
            q = CollectionQuery(
                object_kind="event",
                mode="as_of",
                as_of="2026-03-01T12:00:00.000100Z",
                scope_digest=scope_digest(ctx),
                memory_epoch=tx.memory_epoch(),
                page_size=20,
            )
            page = reader.collection(tx, search, q)
            assert any(obj.ref == r1.event_refs[0].ref and obj.revision == 1 for obj in page.items)
            # +0800 is 03:30Z <= 04:00Z -> rev 1 MUST be superseded (historical).
            tz_ctx = SearchContext.from_request(
                recall_request(query="TEST", mode="as_of", as_of="2026-03-01T04:00:00Z", request_id="TEST-tz-asof"),
                ctx,
                now=core.clock.utc_now(),
                deadline=core.clock.monotonic() + 5.0,
            )
            tz_obj = reader.hydrate(tx, CandidateRef("event", r_tz.event_refs[0].ref, 1, "exact_ref"), tz_ctx)
            assert tz_obj is not None and tz_obj.temporal_status == "historical"
            # Malformed naive timestamp on rev 2 must NOT raise ContractError.
            bad_obj = reader.hydrate(tx, CandidateRef("event", r_bad.event_refs[0].ref, 1, "exact_ref"), tz_ctx)
            assert bad_obj is not None and bad_obj.temporal_status == "current"


def test_summary_embed_never_revives_blocked_and_storage_runs_post_commit_on_close_error(tmp_path, monkeypatch):
    """read_blocked summary part never resurrects; post_commit still runs if _close raises."""
    from scope_recall.core import summary_parts

    with _open_core(tmp_path) as (core, ctx, binding):
        r1 = core.record_event(
            ctx,
            source_event(content="TEST blocked summary source", source_event_key="TEST-blk-1"),
            scope_id="TEST-scope",
        )
        s1_ref = r1.event_refs[0].ref
        now = "2026-12-29T12:00:00Z"
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute(
                "INSERT INTO summary_groups(group_key,kind,subject_ref,scope_id,project_id,branch_id,entry_id,"
                "last_activity,closed,generation,manifest_json,state,covered_units,total_units,next_offset,signature) "
                "VALUES('grp-blk','session','TEST-session','TEST-scope',NULL,NULL,'TEST-agent',?,0,1,?,'pending',0,10,0,'sig')",
                (now, json.dumps([{"ref": s1_ref, "revision": 1, "total": 10}])),
            )
            c_blk = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "summary:grp-blk:0",
                    "predicate": "summary",
                    "value_text": "Deleted part",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [{"source_ref": s1_ref, "source_revision": 1, "quote": "blocked"}],
                },
                Qualification("active", "derived_summary", "grounded_session_summary"),
                recorded_at=now,
            )
            conn.execute(
                "INSERT INTO summary_parts(group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,"
                "dependencies_json) VALUES('grp-blk',1,0,?,?,?,'[]')",
                (c_blk.ref, c_blk.revision, json.dumps([[s1_ref, 1, 0, 10, 10]])),
            )
            conn.execute("UPDATE claims SET read_blocked=1 WHERE claim_id=?", (c_blk.ref,))
            conn.execute(
                "INSERT OR REPLACE INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at,"
                "last_error_code) VALUES('embed',?,?,?,'obsolete',?,'authority_revoked')",
                (c_blk.ref, c_blk.revision, "TEST-scope", now),
            )
            grp = conn.execute("SELECT * FROM summary_groups WHERE group_key='grp-blk'").fetchone()
            summary_parts.update_progress(tx, grp, now=now)
            state_row = conn.execute(
                "SELECT state, last_error_code FROM work_items WHERE work_type='embed' AND subject_ref=?",
                (c_blk.ref,),
            ).fetchone()
            assert (state_row[0], state_row[1]) == ("obsolete", "authority_revoked")

        # post_commit callbacks MUST still run if _close raises after conn.commit().
        ran: list[bool] = []
        real_close = core.storage._close

        def flaky_close(conn, original):
            real_close(conn, original)
            raise OSError("simulated lease release error")

        monkeypatch.setattr(core.storage, "_close", flaky_close)
        with pytest.raises(OSError, match="simulated lease release error"):
            with core.storage.write(ctx) as tx:
                tx.after_commit(lambda: ran.append(True))
                tx._check(write=True).execute("SELECT 1").fetchone()
        monkeypatch.setattr(core.storage, "_close", real_close)
        assert ran == [True]


def test_overview_as_of_future_retraction_and_sql_affinity_boost(tmp_path):
    """overview+as_of sees prior rev; future retraction stays visible; SQL affinity defeats busy month."""
    from tests.v11_support import recall_request

    with _open_core(tmp_path) as (core, ctx, binding):
        # 1. Claim active in Jan, updated in May -> overview as_of March MUST return rev 1.
        s_jan = core.record_event(
            ctx,
            source_event(
                content="TEST jan baseline fact",
                source_event_key="TEST-asof-ov-1",
                occurred_at="2026-01-10T10:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        s_may = core.record_event(
            ctx,
            source_event(
                content="TEST may updated fact",
                source_event_key="TEST-asof-ov-2",
                occurred_at="2026-05-10T10:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            c1 = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "decision",
                    "subject": "TEST-ov-asof",
                    "predicate": "phase",
                    "value_text": "January milestone",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_jan.event_refs[0].ref, "source_revision": 1, "quote": "jan baseline"}
                    ],
                },
                Qualification("active", "direct_report", "explicit_decision"),
                recorded_at="2026-01-10T10:00:00Z",
            )
            tx.claims.append(
                "TEST-scope",
                {
                    "kind": "decision",
                    "subject": "TEST-ov-asof",
                    "predicate": "phase",
                    "value_text": "May milestone",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_may.event_refs[0].ref, "source_revision": 1, "quote": "may updated"}
                    ],
                },
                Qualification("active", "direct_report", "explicit_decision"),
                previous=c1,
                recorded_at="2026-05-10T10:00:00Z",
            )
            # 2. Future-dated retraction (valid_from > now) must stay visible in list_profile_refs.
            c_fut = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "preference",
                    "subject": "owner",
                    "predicate": "style",
                    "value_text": "concise",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_jan.event_refs[0].ref, "source_revision": 1, "quote": "jan baseline"}
                    ],
                },
                Qualification("active", "direct_report", "explicit_preference"),
                recorded_at="2026-01-10T10:00:00Z",
            )
            tx.claims.append(
                "TEST-scope",
                {
                    "kind": "preference",
                    "subject": "owner",
                    "predicate": "style",
                    "value_text": "concise",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": "2027-06-01T00:00:00Z",
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_may.event_refs[0].ref, "source_revision": 1, "quote": "may updated"}
                    ],
                },
                Qualification("retracted", "direct_report", "future_retraction"),
                previous=c_fut,
                recorded_at="2026-05-10T10:00:00Z",
            )
            assert c_fut.ref in tx.claims.list_profile_refs(("owner",), limit=20)
            # 3. Busy month (85 newer unrelated claims + 1 early-month target topic claim).
            c_topic = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "decision",
                    "subject": "TEST-quantum-lattice",
                    "predicate": "milestone",
                    "value_text": "QuantumLattice early month launch",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_jan.event_refs[0].ref, "source_revision": 1, "quote": "jan baseline"}
                    ],
                },
                Qualification("active", "direct_report", "explicit_decision"),
                recorded_at="2026-02-01T01:00:00Z",
            )
            for idx in range(85):
                day = 2 + (idx // 4)
                hour = idx % 4
                tx.claims.append(
                    "TEST-scope",
                    {
                        "kind": "decision",
                        "subject": f"TEST-busy-{idx}",
                        "predicate": "note",
                        "value_text": f"Routine filler milestone {idx}",
                        "conditions": [],
                        "statement_kind": "assertion",
                        "valid_from": None,
                        "valid_to": None,
                        "evidence_spans": [
                            {"source_ref": s_jan.event_refs[0].ref, "source_revision": 1, "quote": "jan baseline"}
                        ],
                    },
                    Qualification("active", "direct_report", "explicit_decision"),
                    recorded_at=f"2026-02-{day:02d}T{hour:02d}:00:00Z",
                )
        ov_asof = core.recall_packet(
            ctx,
            recall_request(
                query="overview TEST-ov-asof",
                mode="overview",
                as_of="2026-03-01T00:00:00Z",
                since="2026-01-01T00:00:00Z",
                until="2026-03-01T00:00:00Z",
                request_id="TEST-ov-asof-req",
            ),
            deadline_seconds=5.0,
        )
        assert any(item["ref"] == c1.ref and item["revision"] == 1 for item in ov_asof["items"])

        ov_topic = core.recall_packet(
            ctx,
            recall_request(
                query="QuantumLattice milestone",
                mode="overview",
                since="2026-01-01T00:00:00Z",
                until="2026-03-01T00:00:00Z",
                request_id="TEST-ov-topic-req",
            ),
            deadline_seconds=5.0,
        )
        assert any(item["ref"] == c_topic.ref for item in ov_topic["items"])


def test_retroactive_suppression_and_atomic_summary_retire(tmp_path):
    """Inherited suppression retracts releases and atomic summary retire requeues completed groups."""

    from tests.v11_support import recall_request

    with _open_core(tmp_path) as (core, ctx, binding):
        # 1. Retroactive claim suppression via _link_evidence records safety_retractions so Snapshot 1->2 withdraws.
        s_pub = core.record_event(
            ctx,
            source_event(content="TEST retro pub alpha", source_event_key="TEST-retro-1"),
            scope_id="TEST-scope",
        )
        s_sup = core.record_event(
            ctx,
            source_event(content="TEST retro sup secret", source_event_key="TEST-retro-2"),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            c_pub = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "TEST-retro-claim",
                    "predicate": "code",
                    "value_text": "RetroAlpha991",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_pub.event_refs[0].ref, "source_revision": 1, "quote": "retro pub alpha"}
                    ],
                },
                Qualification("active", "direct_report", "explicit_fact"),
                recorded_at="2026-06-01T10:00:00Z",
            )
            tx._check(write=True).execute(
                "UPDATE source_events SET suppressed=1 WHERE event_id=?", (s_sup.event_refs[0].ref,)
            )
        req = recall_request(query="TEST-retro-claim RetroAlpha991", mode="current", request_id="TEST-retro-req")
        res = core.recall(ctx, req, deadline_seconds=5.0)
        assert any(i.ref == c_pub.ref for i in res.items)
        with core.storage.write(ctx) as tx:
            tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "TEST-retro-claim",
                    "predicate": "code",
                    "value_text": "RetroAlpha991",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_sup.event_refs[0].ref, "source_revision": 1, "quote": "retro sup secret"}
                    ],
                },
                Qualification("proposed", "direct_report", "inherited_suppression"),
                previous=c_pub,
                advance_head=False,
                recorded_at="2026-06-02T10:00:00Z",
            )
        search = SearchContext.from_request(req, ctx, now=core.clock.utc_now(), deadline=core.clock.monotonic() + 5.0)
        pkt = compile_recall_packet(search, res, core.storage, clock=core.clock)
        assert pkt["items"] == [] and "epoch_changed" in pkt["gaps"]

        # 2. Atomic _retire_transient_summary_embed requeues immediately if group completed concurrently.
        now = core.clock.utc_now()
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute(
                "INSERT INTO summary_groups(group_key,kind,subject_ref,scope_id,project_id,branch_id,entry_id,"
                "last_activity,closed,generation,manifest_json,state,covered_units,total_units,next_offset,signature) "
                "VALUES('grp-race','session','TEST-session','TEST-scope',NULL,NULL,'TEST-agent',?,0,1,?,'complete',"
                "10,10,1,'sig')",
                (now, json.dumps([{"ref": s_pub.event_refs[0].ref, "revision": 1, "total": 10}])),
            )
            c_sum = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "summary:grp-race:0",
                    "predicate": "summary",
                    "value_text": "Race summary",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": s_pub.event_refs[0].ref, "source_revision": 1, "quote": "retro pub alpha"}
                    ],
                },
                Qualification("active", "derived_summary", "grounded_session_summary"),
                recorded_at=now,
            )
            conn.execute(
                "INSERT INTO summary_parts(group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,"
                "dependencies_json) VALUES('grp-race',1,0,?,?,?,'[]')",
                (c_sum.ref, c_sum.revision, json.dumps([[s_pub.event_refs[0].ref, 1, 0, 10, 10]])),
            )
            conn.execute(
                "INSERT OR REPLACE INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                "VALUES('embed',?,?,?,'pending',?)",
                (c_sum.ref, c_sum.revision, "TEST-scope", now),
            )
            claimed = tx.work.claim_next(
                "worker-a", now, lease_seconds=60, limit=5, allowed_work_types=frozenset({"embed"})
            )
            leased = next((row for row in claimed if row.subject_ref == c_sum.ref), None)
            assert leased is not None
        disp, code, state = worker_projection._retire_transient_summary_embed(
            core.storage, core.clock, ctx, leased, started=core.clock.monotonic(), budget=5.0
        )
        assert (disp, code, state) == ("deferred", "summary_ready", "pending")
        # When the group is still waiting, atomic retire marks obsolete/summary_in_progress (not authority_revoked).
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute("UPDATE summary_groups SET state='waiting' WHERE group_key='grp-race'")
            claimed2 = tx.work.claim_next(
                "worker-a", core.clock.utc_now(), lease_seconds=60, limit=5, allowed_work_types=frozenset({"embed"})
            )
            leased2 = next((row for row in claimed2 if row.subject_ref == c_sum.ref), None)
            assert leased2 is not None
        disp2, code2, state2 = worker_projection._retire_transient_summary_embed(
            core.storage, core.clock, ctx, leased2, started=core.clock.monotonic(), budget=5.0
        )
        assert (disp2, code2, state2) == ("obsolete", "summary_in_progress", "obsolete")
        with core.storage.read(ctx) as tx:
            row = (
                tx._check()
                .execute("SELECT state, last_error_code FROM work_items WHERE work_id=?", (leased2.work_id,))
                .fetchone()
            )
            assert (row[0], row[1]) == ("obsolete", "summary_in_progress")


def test_collection_as_of_pagination_preserves_cursor(tmp_path):
    """collection() multi-batch pagination keeps next_cursor when filtered items trigger a second batch."""
    from scope_recall.core.retrieval import CollectionQuery, SearchContext

    from tests.v11_support import recall_request

    b2 = _binding(tmp_path / "page")
    c2 = MemoryCore(CoreConfig(b2))
    c2.initialize()
    ctx2 = _ctx(b2)
    try:
        # Create 4 events where first in sort order has a newer rev at same ms (dropped in hydrate as historical).
        ev_refs = []
        for idx in range(4):
            ev = c2.record_event(
                ctx2,
                source_event(
                    content=f"TEST page item {idx}",
                    source_event_key=f"TEST-page-{idx}",
                    source_revision=1,
                    occurred_at="2026-03-01T12:00:00.000000Z",
                ),
                scope_id="TEST-scope",
            )
            ev_refs.append((ev.event_refs[0].ref, f"TEST-page-{idx}"))
        ev_refs.sort()
        # Supersede the smallest ref within 50us so SQL keeps it and collection() drops it as historical.
        c2.record_event(
            ctx2,
            source_event(
                content="TEST page superseded",
                source_event_key=ev_refs[0][1],
                source_revision=2,
                occurred_at="2026-03-01T12:00:00.000050Z",
            ),
            scope_id="TEST-scope",
        )
        as_of = "2026-03-01T12:00:00.000100Z"
        s_ctx = SearchContext.from_request(
            recall_request(query="TEST", mode="as_of", as_of=as_of, request_id="TEST-page-asof"),
            ctx2,
            now=c2.clock.utc_now(),
            deadline=c2.clock.monotonic() + 5.0,
        )
        reader = RetrievalStorage(clock=c2.clock)
        seen_refs: list[tuple[str, int]] = []
        cursor = None
        with c2.storage.read(ctx2) as tx:
            q = CollectionQuery(
                object_kind="event",
                mode="as_of",
                as_of=as_of,
                scope_digest=scope_digest(ctx2),
                memory_epoch=tx.memory_epoch(),
                page_size=2,
            )
            for _ in range(5):
                page = reader.collection(tx, s_ctx, q, cursor=cursor)
                seen_refs.extend((obj.ref, obj.revision) for obj in page.items)
                cursor = page.next_cursor
                if cursor is None:
                    break
        assert len(seen_refs) == 4
        assert (ev_refs[0][0], 2) in seen_refs
        for ref, _ in ev_refs[1:]:
            assert (ref, 1) in seen_refs
    finally:
        c2.recall_diagnostics.close()


def test_prematch_timeout_defers_candidate_matching_out_of_write_lease(tmp_path, monkeypatch):
    """When read-phase candidate prematch hits SQLite interrupt, capture commits cleanly and defers matching."""

    with _open_core(tmp_path / "prematch_defer") as (core, ctx, binding):
        ev0 = core.record_event(
            ctx,
            source_event(content="TEST quantum router baseline", source_event_key="TEST-pm-seed"),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            cand = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "quantum-router",
                    "predicate": "firmware_channel",
                    "value_text": "canary",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {
                            "source_ref": ev0.event_refs[0].ref,
                            "source_revision": 1,
                            "quote": "TEST quantum router baseline",
                        }
                    ],
                },
                Qualification("proposed", "direct_report", "test_proposal"),
                recorded_at=core.clock.utc_now(),
            )
            tx.candidates.register(cand.ref, cand.revision, observed_at=core.clock.utc_now())

        write_match_calls = 0
        real_match = CandidateIntake.matching_candidates_for_event

        def spy_match(self, *args, **kwargs):
            nonlocal write_match_calls
            if getattr(self._tx, "_Transaction__writable", False):
                write_match_calls += 1
                return real_match(self, *args, **kwargs)
            exc = sqlite3.OperationalError("interrupted")
            exc.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
            raise exc

        monkeypatch.setattr(CandidateIntake, "matching_candidates_for_event", spy_match)
        receipt = core.record_event(
            ctx,
            source_event(
                content="TEST quantum-router firmware_channel canary verified",
                source_event_key="TEST-pm-live",
            ),
            scope_id="TEST-scope",
            remaining_seconds=2.0,
        )
        assert receipt.durability == "persisted"
        assert write_match_calls == 0
        assert len(receipt.candidate_triggers) == 1
        assert receipt.candidate_triggers[0].truncated is True

        # Background worker resume picks up the deferred truncated trigger and links the candidate cleanly.
        monkeypatch.setattr(CandidateIntake, "matching_candidates_for_event", real_match)
        with core.storage.read(ctx) as tx:
            page = tx.candidates.next_source_page()
        assert page is not None and page[0] == receipt.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            linked = tx.candidates.resume_source_pages(now=core.clock.utc_now(), page=page)
        assert linked >= 1


def test_short_hook_write_disables_wal_autocheckpoint_and_worker_flushes_passively(tmp_path):
    """Short-deadline interactive writes avoid mid-commit auto-checkpoint stalls; worker flushes WAL passively."""
    with _open_core(tmp_path / "wal_auto") as (core, ctx, binding):
        with core.storage.write(ctx, remaining_seconds=3.5) as tx:
            assert tx._check().execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
        with core.storage.write(ctx, remaining_seconds=30.0) as tx:
            assert tx._check().execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 2000
        # Passive checkpoint returns cleanly whether or not WAL meets threshold.
        assert isinstance(core.storage.passive_wal_checkpoint(ctx, remaining_seconds=2.0, min_wal_bytes=1), bool)


def test_shared_readonly_vector_store_releases_stale_generation_mmaps(tmp_path, monkeypatch):
    """Rotating cache generation lets release_stale_readonly_mappings() unmap old files for Windows _collect."""
    from scope_recall.vector.sqlite_store import (
        SharedReadonlySQLiteVectorStore,
        SQLiteVectorStore,
        release_stale_readonly_mappings,
    )

    db_path = tmp_path / "vectors.sqlite3"
    writer = SQLiteVectorStore(db_path, table_name="scope_recall", dimensions=8)
    reader = SharedReadonlySQLiteVectorStore(db_path, table_name="scope_recall", dimensions=8)
    try:
        writer.open()
        writer.upsert_records(
            [
                {
                    "id": f"p10:ev-{i}@1:sp",
                    "scope_id": "TEST-scope",
                    "source": "s",
                    "target": "{}",
                    "updated_at": "2026-12-01T00:00:00Z",
                    "vector": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(i + 1)],
                }
                for i in range(4)
            ]
        )
        writer.maintain_index(max_rows=100)
        gen1 = writer._get_meta_text("cache_generation")
        assert gen1

        reader.open_existing()
        hits = reader.search([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], scope_id="TEST-scope", limit=2)
        assert hits
        assert reader._delegate()._mapped.generation == gen1
        assert reader._delegate()._mapped.scopes

        # Simulate a separate worker OS process rotating generation without in-process pool access.
        monkeypatch.setattr(sqlite_store, "_release_shared_readonly_mappings", lambda _path: None)
        writer.delete_by_ids([f"p10:ev-{i}@1:sp" for i in range(2)])
        with writer._store_locked():
            conn = writer._require_conn()
            conn.execute("BEGIN IMMEDIATE")
            writer._mapped.invalidate_for_purge(conn)
            conn.commit()
        writer.maintain_index(max_rows=100)
        gen2 = writer._get_meta_text("cache_generation")
        assert gen2 != gen1
        assert reader._delegate()._mapped.generation == gen1
        assert reader._delegate()._mapped.scopes

        # Reaping stale mmaps releases the retired generation without needing a new search.
        assert release_stale_readonly_mappings() >= 1
        assert not reader._delegate()._mapped.scopes

        # Now _collect can unlink every gen1 file cleanly even on Windows.
        with writer._store_locked():
            conn = writer._require_conn()
            pending = writer._mapped._collect_post_commit(conn)
        assert pending is False
        leftover_gen1 = list(writer._mapped.root.glob(f"{gen1}-*"))
        assert leftover_gen1 == []
    finally:
        reader.close()
        writer.close()


def test_local_gatekeeper_reserve_and_empty_sql_vector_salvage(tmp_path, monkeypatch):
    """When SQL times out with 0 seeds under an active gatekeeper, reclaimed headroom salvages vector hits."""
    from scope_recall.core import recall_channels, retrieval_storage
    from scope_recall.core.recall_gatekeeper import GatekeeperVerdict
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    from tests.v11_support import recall_request

    class FakeLocalScorer:
        def is_available(self):
            return True

        def score(self, query, texts, *, remaining_seconds):
            return [0.9 for _ in texts]

    gate = CompositeGatekeeper(mode="auto", local_scorer=FakeLocalScorer())
    assert gate.prefers_local_scorer is True

    binding = _binding(tmp_path / "salvage_vec")
    ev_holder: list[tuple[str, int]] = []

    class FakeVectorPort:
        available = True
        reports_searched_scopes = True

        def search(self, context, *, limit, remaining_seconds, prefetched=None, searched_scopes=None):
            if searched_scopes is not None:
                searched_scopes.add("TEST-scope")
            ref, rev = ev_holder[0]
            space = core.recall_pipeline.policy.embedding_space_id
            return (
                retrieval_storage.CandidateRef(
                    "event",
                    ref,
                    rev,
                    "vector",
                    rank=1,
                    vector_score=0.92,
                    vector_id=f"p10:{ref}@{rev}:{space}",
                    embedding_space=space,
                ),
            )

    class AlwaysKeepGate:
        is_off = False
        prefers_local_scorer = True

        def evaluate(self, request, *, remaining_seconds):
            return GatekeeperVerdict(
                "local_onnx",
                tuple(c.key for c in request.candidates),
            )

    core = MemoryCore(CoreConfig(binding), vectors=FakeVectorPort(), gatekeeper=AlwaysKeepGate())
    core.initialize()
    ctx = _ctx(binding)
    try:
        rec = core.record_event(
            ctx,
            source_event(
                content="TEST polaris telescope mirror calibration succeeded",
                source_event_key="TEST-salvage-1",
            ),
            scope_id="TEST-scope",
        )
        ev_holder.append((rec.event_refs[0].ref, rec.event_refs[0].revision))

        def slow_sql(self, tx, context, gaps, raw, budget):
            gaps.append("deadline_exceeded_lexical")
            gaps.append("deadline_exceeded_collect")
            return True

        monkeypatch.setattr(recall_channels.RecallChannels, "_collect_sql", slow_sql)
        result = core.recall_packet(
            ctx,
            recall_request(query="TEST polaris mirror calibration", mode="auto", request_id="TEST-salvage-req"),
            deadline_seconds=3.0,
        )
        assert result["status"] == "partial"
        assert [item["ref"] for item in result["items"]] == [rec.event_refs[0].ref]
        assert "deadline_exceeded_collect" in result["gaps"]
    finally:
        core.recall_diagnostics.close()


def test_searched_terms_avoids_redundant_ceiling_rescan_when_budget_terms_suffice(tmp_path, monkeypatch):
    """When enough terms fit in _LEXICAL_POSTING_BUDGET, _searched_terms skips rescanning to 10% ceiling."""

    with _open_core(tmp_path / "df_cap") as (core, ctx, binding):
        for i in range(4):
            core.record_event(
                ctx,
                source_event(
                    content=f"TEST alpha beta gamma delta epsilon zeta commonterm item {i}",
                    source_event_key=f"TEST-dfcap-{i}",
                ),
                scope_id="TEST-scope",
            )
        calls: list[int | None] = []
        real_df = lexical_index.document_frequency

        def spy_df(conn, terms, *, limit=None):
            calls.append(limit)
            return real_df(conn, terms, limit=limit)

        monkeypatch.setattr(lexical_index, "document_frequency", spy_df)
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_POSTING_BUDGET", 3)
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_MIN_TERMS", 2)
        monkeypatch.setattr(retrieval_storage, "_common_term_ceiling", lambda _tx: 100)
        with core.storage.read(ctx) as tx:
            # Simulate _mature_primary_anchors warming cache at _LEXICAL_POSTING_BUDGET + 1 (=4).
            terms = ("alpha", "beta", "gamma", "commonterm")
            # Insert a smaller set for alpha/beta so they are <= budget (3) while commonterm saturates at 4.
            tx.remembered(("lexical_df_cache",), dict).update(
                {"alpha": (2, 4), "beta": (2, 4), "gamma": (2, 4), "commonterm": (4, 4)}
            )
            searched, _cut = retrieval_storage._searched_terms(tx, terms)
            assert "alpha" in searched and "beta" in searched
            # Zero redundant SQL rescans up to ceiling=100!
            assert calls == []


def test_session_injection_coalesces_duplicate_event_withdrawal_notices(tmp_path):
    """One delivered event supporting multiple withdrawn claims renders a single withdrawal line and acks all keys."""

    with _open_core(tmp_path / "dedup_withdraw") as (core, ctx, binding):
        ev = core.record_event(
            ctx,
            source_event(
                content="TEST server_a uses port 8080 and server_b uses port 9090",
                source_event_key="TEST-dw-ev",
            ),
            scope_id="TEST-scope",
        )
        ev_ref = ev.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            c1 = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "server_a",
                    "predicate": "port",
                    "value_text": "8080",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": ev_ref, "source_revision": 1, "quote": "server_a uses port 8080"}
                    ],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-12-01T00:00:00+00:00",
            )
            c2 = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "server_b",
                    "predicate": "port",
                    "value_text": "9090",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": ev_ref, "source_revision": 1, "quote": "server_b uses port 9090"}
                    ],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-12-01T00:00:00+00:00",
            )
            # Mark event as delivered in this session.
            tx._check(write=True).execute(
                "INSERT INTO session_brief_injections("
                "entry_id,session_id,object_kind,object_ref,revision,delivered_at,"
                "delivery_compacted_at,delivery_compacted_seq,source,notice_marker,delivery_level) "
                "VALUES (?,?,'event',?,1,?,NULL,0,'brief',NULL,'full')",
                (briefing.session_entry(ctx), ctx.session_id, ev_ref, "2026-12-01T00:00:01+00:00"),
            )
            # Retract BOTH supported claims!
            for c in (c1, c2):
                tx.claims.append(
                    "TEST-scope",
                    dict(c.payload, value_text=""),
                    Qualification("retracted", "direct_report", "explicit_retraction"),
                    recorded_at="2026-12-01T00:01:00+00:00",
                    previous=c,
                    advance_head=True,
                )

        prepared = core.prepare_session_injection(ctx, "", remaining_seconds=5.0)
        notices = prepared["_injection"]["notices"]
        assert len(notices) == 1
        assert notices[0]["text"].count("withdrawn; do not rely on it.") == 1
        assert len(notices[0]["targets"]) == 2
        reason = core.confirm_session_brief(ctx, prepared, remaining_seconds=5.0)
        assert reason in {"injection_delivered", "brief_delivered"}
        # Subsequent preparation emits 0 notices because both claim keys were acknowledged.
        prepared2 = core.prepare_session_injection(ctx, "", remaining_seconds=5.0)
        assert prepared2["_injection"]["notices"] == []


def test_worker_source_page_interrupt_defers_poison_without_head_of_line_livelock(tmp_path, monkeypatch):
    """When one truncated trigger hits SQLITE_INTERRUPT, worker skips/defers it so queued triggers still drain."""
    from scope_recall.core.worker import WorkerConfig, _resume_admission

    with _open_core(tmp_path / "hol_livelock") as (core, ctx, binding):
        ev1 = core.record_event(
            ctx, source_event(content="TEST alpha poison source", source_event_key="TEST-hol-1"), scope_id="TEST-scope"
        )
        ev2 = core.record_event(
            ctx, source_event(content="TEST beta healthy source", source_event_key="TEST-hol-2"), scope_id="TEST-scope"
        )
        r1, r2 = ev1.event_refs[0].ref, ev2.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute(
                "INSERT OR REPLACE INTO candidate_source_triggers"
                "(source_ref,source_revision,matched_count,scheduled_count,truncated,processed_at) "
                "VALUES (?,1,0,0,1,'2026-01-01T00:00:00+00:00'), (?,1,0,0,1,'2026-01-02T00:00:00+00:00')",
                (r1, r2),
            )

        real_next = CandidateIntake.next_source_page

        def flaky_next(self, *, target=None):
            if target is not None and target[0] == r1:
                exc = sqlite3.OperationalError("interrupted")
                exc.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
                raise exc
            return real_next(self, target=target)

        monkeypatch.setattr(CandidateIntake, "next_source_page", flaky_next)
        _resume_admission(
            core.storage,
            core.clock,
            ctx,
            WorkerConfig(owner_id="test-worker"),
            started=core.clock.monotonic(),
            budget=20.0,
            candidate_available=True,
        )
        with core.storage.read(ctx) as tx:
            rows = {
                row["source_ref"]: (int(row["truncated"]), str(row["processed_at"]))
                for row in tx._check().execute(
                    "SELECT source_ref,truncated,processed_at FROM candidate_source_triggers"
                )
            }
        # Poison trigger was deferred past 2026-01-02 AND the healthy trigger behind it completed cleanly!
        assert rows[r2][0] == 0
        assert rows[r1][0] == 1 and rows[r1][1] > "2026-01-02T00:00:00+00:00"


def test_searched_terms_never_leaks_saturated_stopwords_into_cut(tmp_path, monkeypatch):
    """When budget_eligible >= _LEXICAL_MIN_TERMS skips ceiling rescan, saturated stopwords stay out of cut."""

    with _open_core(tmp_path / "df_stopword") as (core, ctx, binding):
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_POSTING_BUDGET", 3)
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_MIN_TERMS", 2)
        monkeypatch.setattr(retrieval_storage, "_common_term_ceiling", lambda _tx: 100)
        with core.storage.read(ctx) as tx:
            tx.remembered(("lexical_df_cache",), dict).update(
                {"alpha": (2, 4), "beta": (2, 4), "gamma": (2, 4), "stopword": (4, 4)}
            )
            searched, cut = retrieval_storage._searched_terms(tx, ("alpha", "beta", "gamma", "stopword"))
            assert "stopword" not in searched
            assert "stopword" not in cut


def test_shared_readonly_reaper_survives_close_and_immediate_reopen(tmp_path):
    """Closing the last shared read-only store and immediately reopening keeps a live non-stopped reaper."""

    db_path = tmp_path / "reaper_reopen.sqlite3"
    writer = sqlite_store.SQLiteVectorStore(db_path, table_name="scope_recall", dimensions=4)
    writer.open()
    writer.close()

    r1 = sqlite_store.SharedReadonlySQLiteVectorStore(db_path, table_name="scope_recall", dimensions=4)
    r2 = sqlite_store.SharedReadonlySQLiteVectorStore(db_path, table_name="scope_recall", dimensions=4)
    try:
        r1.open_existing()
        state1 = sqlite_store._REAP_STATE
        assert state1 is not None and state1[0].is_alive() and not state1[1].is_set()
        r1.close()
        assert state1[1].is_set()
        r2.open_existing()
        state2 = sqlite_store._REAP_STATE
        assert state2 is not None and state2 is not state1
        assert state2[0].is_alive() and not state2[1].is_set()
    finally:
        r2.close()


def test_session_injection_withdrawal_keeps_distinct_revisions_separate(tmp_path):
    """Withdrawn event@1 and event@2 emit separate withdrawal notices instead of dropping rev 2."""

    with _open_core(tmp_path / "rev_withdraw") as (core, ctx, binding):
        ev1 = core.record_event(
            ctx,
            source_event(content="TEST node uses port 7001", source_event_key="TEST-rw-ev", source_revision=1),
            scope_id="TEST-scope",
        )
        ev2 = core.record_event(
            ctx,
            source_event(content="TEST node uses port 7002", source_event_key="TEST-rw-ev", source_revision=2),
            scope_id="TEST-scope",
        )
        ev_ref = ev1.event_refs[0].ref
        assert ev2.event_refs[0].ref == ev_ref
        with core.storage.write(ctx) as tx:
            c2 = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "node",
                    "predicate": "port",
                    "value_text": "7002",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [{"source_ref": ev_ref, "source_revision": 2, "quote": "node uses port 7002"}],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-12-01T00:00:00+00:00",
            )
            entry = briefing.session_entry(ctx)
            for rev in (1, 2):
                tx._check(write=True).execute(
                    "INSERT INTO session_brief_injections("
                    "entry_id,session_id,object_kind,object_ref,revision,delivered_at,"
                    "delivery_compacted_at,delivery_compacted_seq,source,notice_marker,delivery_level) "
                    "VALUES (?,?,'event',?,?,?,NULL,0,'brief',NULL,'full')",
                    (entry, ctx.session_id, ev_ref, rev, "2026-12-01T00:00:01+00:00"),
                )
            # Retract c2 and suppress ev1/ev2 so both delivered revisions withdraw.
            tx.claims.append(
                "TEST-scope",
                dict(c2.payload, value_text=""),
                Qualification("retracted", "direct_report", "explicit_retraction"),
                recorded_at="2026-12-01T00:01:00+00:00",
                previous=c2,
                advance_head=True,
            )
            tx._check(write=True).execute("UPDATE source_events SET suppressed=1 WHERE event_id=?", (ev_ref,))

        prepared = core.prepare_session_injection(ctx, "", remaining_seconds=5.0)
        texts = [n["text"] for n in prepared["_injection"]["notices"]]
        assert any(f"{ev_ref}@1: withdrawn; do not rely on it." in t for t in texts)
        assert any(f"{ev_ref}@2: withdrawn; do not rely on it." in t for t in texts)


def test_recall_log_cancel_interrupts_busy_checkpoint_within_close_timeout(tmp_path):
    """Held reader snapshot causing busy wal_checkpoint(TRUNCATE) must not block close() for 5+ seconds."""
    from scope_recall.core.recall_log_storage import LogPolicy, RecallLogStore
    from scope_recall.core.recall_log_writer import RecallLogWriter

    db_path = tmp_path / "recall.sqlite3"
    store = RecallLogStore(db_path, LogPolicy())
    writer = RecallLogWriter(store)
    writer.submit(
        {
            "ref": "recall-diag:init",
            "timestamp": "2026-12-01T00:00:00+00:00",
            "installation_id": "TEST-install",
            "session_id": "TEST-s",
            "request_id": "r0",
            "phase": "compile",
            "status": "ok",
        }
    )
    assert writer.flush(2.0)

    # Hold an active read snapshot so TRUNCATE checkpoint reports busy.
    reader = sqlite3.connect(db_path)
    try:
        reader.execute("BEGIN")
        reader.execute("SELECT COUNT(*) FROM attempts").fetchone()
        writer.submit(
            {
                "ref": "recall-diag:busy",
                "timestamp": "2026-12-01T00:00:01+00:00",
                "installation_id": "TEST-install",
                "session_id": "TEST-s",
                "request_id": "r1",
                "phase": "compile",
                "status": "ok",
            }
        )
        t0 = time.monotonic()
        closed = writer.close(timeout=0.6)
        elapsed = time.monotonic() - t0
        assert closed is True
        assert elapsed < 1.2
    finally:
        reader.close()


def test_overview_spread_survives_reranker_and_packet_compiler(tmp_path):
    """Promoted overview milestones keep their slots through RecallPacketCompiler when rerank scores are < 0.25."""
    from scope_recall.core.recall_budget import RerankedCandidate, rerank_fallback
    from scope_recall.core.recall_packet import RecallPacketCompiler
    from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchContext, SearchLimits

    with _open_core(tmp_path / "ov_rerank") as (core, ctx, binding):
        ov_cand = RerankedCandidate("claim", "claim-ov", 1, "overview", rank=1, rerank_score=0.05)
        lex_cand = RerankedCandidate("event", "event-lex", 1, "lexical", rank=2, rerank_score=0.90)
        assert rerank_fallback(ov_cand) is False
        assert rerank_fallback(RerankedCandidate("event", "event-low", 1, "lexical", rank=3, rerank_score=0.05)) is True

        sc = SearchContext(
            "TEST broad review",
            "current",
            None,
            (),
            SearchLimits(max_items=2),
            core.clock.monotonic() + 5.0,
            "2026-12-10T00:00:00+00:00",
            ctx,
        )
        ov_obj = RetrievedObject(
            "claim-ov",
            1,
            "claim",
            "milestone june",
            "human_direct",
            "current",
            "scope",
            (),
            "direct_report",
            True,
            ("claim",),
        )
        lex_obj = RetrievedObject(
            "event-lex",
            1,
            "event",
            "recent dec",
            "human_direct",
            "current",
            "scope",
            (),
            "direct_report",
            True,
            ("event",),
        )
        ordered = RecallPacketCompiler._ordered(sc, [(ov_cand, ov_obj), (lex_cand, lex_obj)], sc.limits)
        assert ordered[0][0].ref == "claim-ov"
        # Pure overview mode preserves stratified order without event_admission_order reshuffling.
        ov_sc = SearchContext(
            "TEST overview",
            "overview",
            None,
            (),
            SearchLimits(max_items=2),
            core.clock.monotonic() + 5.0,
            "2026-12-10T00:00:00+00:00",
            ctx,
        )
        e1 = CandidateRef("event", "ev-1", 1, "overview", rank=1)
        e2 = CandidateRef("event", "ev-2", 1, "overview", rank=2)
        o1 = RetrievedObject(
            "ev-1", 1, "event", "x " * 400, "human_direct", "current", "scope", (), "direct_report", True, ("event",)
        )
        o2 = RetrievedObject(
            "ev-2", 1, "event", "short", "human_direct", "current", "scope", (), "direct_report", True, ("event",)
        )
        assert [p[0].ref for p in RecallPacketCompiler._ordered(ov_sc, [(e1, o1), (e2, o2)], ov_sc.limits)] == [
            "ev-1",
            "ev-2",
        ]


def test_overview_hydrate_interrupt_preserves_partial_milestones(tmp_path):
    """SQLITE_INTERRUPT during a later bucket's hydration keeps already-hydrated overview milestones."""
    from scope_recall.core.overview_storage import OverviewOptions, _hydrate_stratified
    from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchContext, SearchLimits

    with _open_core(tmp_path / "ov_int") as (core, ctx, binding):
        sc = SearchContext(
            "TEST year overview",
            "overview",
            None,
            (),
            SearchLimits(max_items=4),
            core.clock.monotonic() + 5.0,
            "2026-12-10T00:00:00+00:00",
            ctx,
        )
        c1 = CandidateRef("claim", "c1", 1, "overview", rank=1)
        c2 = CandidateRef("claim", "c2", 1, "overview", rank=2)
        calls = 0

        def flaky_admit(cand):
            nonlocal calls
            calls += 1
            if calls == 2:
                exc = sqlite3.OperationalError("interrupted")
                exc.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
                raise exc
            return RetrievedObject(
                cand.ref,
                1,
                "claim",
                "kept milestone",
                "human_direct",
                "current",
                "scope",
                (),
                "direct_report",
                True,
                ("claim",),
            )

        gaps: list[str] = []
        with core.storage.read(ctx) as tx:
            hydrated = _hydrate_stratified(
                tx,
                sc,
                object(),
                ({"2026-06": [c1], "2026-09": [c2]}, ["2026-06", "2026-09"], 4),
                clock=core.clock,
                gaps=gaps,
                options=OverviewOptions(limit=4, admit=flaky_admit),
            )
        assert [c.ref for c, _ in hydrated] == ["c1"]
        assert "deadline_exceeded_hydrate" in gaps


def test_overview_as_of_blocks_future_episode_revision(tmp_path):
    """mode='overview' with as_of must not return an episode revision recorded after as_of."""
    with _open_core(tmp_path / "ov_asof") as (core, ctx, binding):
        ev = core.record_event(
            ctx,
            source_event(
                content="TEST june milestone kickoff notes",
                source_event_key="TEST-asof-ev",
                occurred_at="2026-06-15T10:00:00+00:00",
            ),
            scope_id="TEST-scope",
        )
        ev_ref = ev.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            ep_id = "episode-asof-test-1"
            conn.execute(
                "INSERT INTO episodes(episode_id,scope_id,anchor_key,anchor_kind,series_key,current_revision) "
                "VALUES (?,?,?,'task',?,2)",
                (ep_id, "TEST-scope", "task:asof:1", "series:asof:1"),
            )
            r1_json = json.dumps({"summary": "June v1 kickoff", "evidence_refs": [f"{ev_ref}@1"]})
            r2_json = json.dumps({"summary": "September SECRET FUTURE CONCLUSION", "evidence_refs": [f"{ev_ref}@1"]})
            conn.execute(
                "INSERT INTO episode_versions(episode_id,revision,state,resume_json,source_watermark,recorded_at) "
                "VALUES (?,1,'open',?,'w1','2026-06-15T12:00:00+00:00'), "
                "(?,2,'completed',?,'w2','2026-09-01T12:00:00+00:00')",
                (ep_id, r1_json, ep_id, r2_json),
            )
            conn.execute(
                "INSERT INTO evidence_links"
                "(object_kind,object_ref,object_revision,source_ref,source_revision,relation,quote) "
                "VALUES ('episode',?,1,?,1,'derived_from',''), ('episode',?,2,?,1,'derived_from','')",
                (ep_id, ev_ref, ep_id, ev_ref),
            )
        from tests.v11_support import recall_request

        req = recall_request(
            query="TEST overview",
            mode="overview",
            request_id="TEST-ov-asof",
            as_of="2026-06-30T00:00:00+00:00",
            since="2026-01-01T00:00:00+00:00",
        )
        packet = core.recall_packet(ctx, req, deadline_seconds=3.0)
        joined = " ".join(str(item.get("content", "")) for item in packet["items"])
        assert "SECRET FUTURE CONCLUSION" not in joined


def test_capture_staging_purge_isolates_single_file_oserror(tmp_path, monkeypatch):
    """A single unreadable staged file must not abort purging subsequent matching files in the partition."""
    from scope_recall.core import capture_staging

    storedir = tmp_path / "staging_iso"
    storedir.mkdir()
    db_file = storedir / "memory.sqlite3"
    db_file.write_bytes(b"")
    body1 = {
        "context": {"project_id": None, "branch_id": None, "session_id": "s1"},
        "entry_state_version": 1,
        "content": "TEST bad locked file",
    }
    body2 = {
        "context": {"project_id": None, "branch_id": None, "session_id": "s1"},
        "entry_state_version": 1,
        "content": "TEST delete me",
    }
    assert capture_staging.keep(storedir, db_file, "TEST-scope", "tok1", body1) is True
    assert capture_staging.keep(storedir, db_file, "TEST-scope", "tok2", body2) is True
    paths = capture_staging.pending_paths(storedir, ("TEST-scope",), None, None)
    assert len(paths) == 2
    p1, p2 = paths
    real_retry = capture_staging._read_with_retry

    def flaky_read(path):
        if path == p1:
            raise PermissionError("locked by another process")
        return real_retry(path)

    monkeypatch.setattr(capture_staging, "_read_with_retry", flaky_read)
    removed = capture_staging.purge_matching(storedir, ("TEST-scope",), None, None, lambda _payload: True)
    assert removed == 1
    assert p1.exists()
    assert not p2.exists()


def test_remote_record_reader_caps_direct_wait_for_multi_line_inbox_fallback():
    """Remote allow_inbox_fallback caps direct write probes so a busy lease leaves budget for batch inbox fallback."""

    from scope_recall.adapters.clients.record_reader import RecordLines, RecordReader

    waits: list[tuple[bool, float]] = []
    now = [0.0]

    class FakeHook:
        host = "claude-code"
        diagnostics = SimpleNamespace(
            capture_disposition=None,
            capture_error_code=None,
            capture_error_detail=None,
            capture_error_type=None,
            capture_settled=False,
        )

        def remaining(self, deadline):
            return max(0.0, deadline - now[0])

        def capture(self, context, audience, event, *, deadline, via_inbox, gaps, wait):
            waits.append((via_inbox, wait))
            if not via_inbox:
                now[0] += wait
                self.diagnostics.capture_settled = False
                self.diagnostics.capture_disposition = None
                self.diagnostics.capture_error_code = "STORAGE_UNAVAILABLE"
                self.diagnostics.capture_error_detail = "busy"
            else:
                now[0] += 0.05
                self.diagnostics.capture_settled = True
                self.diagnostics.capture_disposition = "queued"
                self.diagnostics.capture_error_code = None

    reader = RecordReader(FakeHook())
    remote = RecordLines(start=0, lines=[], allow_inbox_fallback=True)
    deadline = 4.5
    for idx in range(5):
        settled = reader._captured_for_good(
            None,
            None,
            {"content": f"line {idx}", "source_event_key": f"k-{idx}"},
            deadline=deadline,
            removed=0,
            remote=remote,
        )
        assert settled is True
    assert remote.outcomes.get("queued") == 5
    # First direct probe is capped <= 0.75s, subsequent probes <= 0.15s, total elapsed < 2.0s for 5 lines!
    direct_waits = [w for via, w in waits if not via]
    assert direct_waits[0] <= 0.75
    assert all(w <= 0.15 for w in direct_waits[1:])
    assert now[0] < 2.0


def test_remote_record_reader_skip_direct_expired_returns_false_without_stale_settled():
    """When skip_direct=True coincides with expired deadline, stale capture_durability='queued' cannot drop a line."""
    from scope_recall.adapters.clients.hook_answer import HookDiagnostics
    from scope_recall.adapters.clients.record_reader import RecordLines, RecordReader

    class StaleHook:
        host = "claude-code"

        def __init__(self) -> None:
            self.diagnostics = HookDiagnostics()
            self.diagnostics.capture_stage = "ingress"
            self.diagnostics.capture_durability = "queued"
            self.calls = 0

        def remaining(self, deadline: float) -> float:
            return 0.01

        def capture(self, *args, **kwargs):
            self.calls += 1

    hook = StaleHook()
    reader = RecordReader(hook)
    remote = RecordLines(start=0, lines=[], allow_inbox_fallback=True, outcomes={"queued": 1})
    settled = reader._captured_for_good(
        None,
        None,
        {"content": "never lose me", "source_event_key": "k-drop"},
        deadline=4.5,
        removed=0,
        remote=remote,
    )
    assert hook.calls == 0
    assert settled is False
    assert hook.diagnostics.capture_settled is False


def test_searched_terms_ignores_df_one_when_checking_budget_eligible(tmp_path, monkeypatch):
    """Novel prompt-only df==1 terms must not trick _searched_terms into dropping real 20k..ceiling corpus terms."""
    from scope_recall.core import lexical_index, retrieval_storage

    with _open_core(tmp_path / "df_one") as (core, ctx, binding):
        refetched: list[tuple[tuple[str, ...], int | None]] = []

        def fake_df(conn, terms, *, limit=None):
            refetched.append((tuple(terms), limit))
            return {term: (6 if term == "realterm" else 1) for term in terms}

        monkeypatch.setattr(lexical_index, "document_frequency", fake_df)
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_POSTING_BUDGET", 3)
        monkeypatch.setattr(retrieval_storage, "_LEXICAL_MIN_TERMS", 2)
        monkeypatch.setattr(retrieval_storage, "_common_term_ceiling", lambda _tx: 100)
        with core.storage.read(ctx) as tx:
            tx.remembered(("lexical_df_cache",), dict).update(
                {"novel1": (1, 4), "novel2": (1, 4), "novel3": (1, 4), "realterm": (4, 4)}
            )
            searched, _cut = retrieval_storage._searched_terms(tx, ("novel1", "novel2", "novel3", "realterm"))
            assert "realterm" in searched
            assert any(limit == 100 and "realterm" in terms for terms, limit in refetched)


def test_suppressed_partition_covering_index_used_without_analyze_and_as_of_summaries_fenced(tmp_path):
    """claim_suppressed_partition is picked without ANALYZE, and as_of fences summaries across modes."""

    from tests.v11_support import recall_request

    with _open_core(tmp_path / "cov_asof") as (core, ctx, binding):
        with core.storage.read(ctx) as tx:
            plan = [
                row[3]
                for row in tx._check().execute(
                    "EXPLAIN QUERY PLAN "
                    "SELECT claim_id,subject,predicate,current_revision FROM claims "
                    "WHERE scope_id=? AND project_id IS ? AND branch_id IS ? AND suppressed=1 AND read_blocked=0",
                    ("TEST-scope", None, None),
                )
            ]
        assert any("COVERING INDEX claim_suppressed_partition" in line for line in plan), plan

        # Seed a June event and a July summary claim, then verify mode='current' + as_of refuses the July summary.
        ev = core.record_event(
            ctx,
            source_event(
                content="TEST june project launch baseline note",
                source_event_key="TEST-sum-asof",
                occurred_at="2026-06-10T10:00:00+00:00",
            ),
            scope_id="TEST-scope",
        )
        ev_ref = ev.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            sc = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "session",
                    "predicate": "summary",
                    "value_text": "JULY FUTURE SUMMARY SECRET",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": ev_ref, "source_revision": 1, "quote": "june project launch baseline"}
                    ],
                },
                Qualification("active", "derived_summary", "session_summary"),
                recorded_at="2026-07-15T10:00:00+00:00",
            )
            conn.execute(
                "INSERT INTO summary_groups"
                "(group_key,kind,subject_ref,scope_id,project_id,branch_id,entry_id,last_activity,"
                "closed,generation,manifest_json,state,covered_units,total_units,next_offset,signature) "
                "VALUES ('g1','session','s1','TEST-scope',NULL,NULL,'local','2026-07-15T10:00:00+00:00',"
                "1,1,'[]','complete',1,1,1,'sig1')"
            )
            conn.execute(
                "INSERT INTO summary_parts(group_key,generation,ordinal,claim_ref,claim_revision,"
                "coverage_json,dependencies_json) VALUES ('g1',1,0,?,1,'[1]','[]')",
                (sc.ref,),
            )

        for mode in ("overview", "current"):
            req = recall_request(
                query="TEST 2026 year overview",
                mode=mode,
                request_id=f"TEST-sum-asof-{mode}",
                as_of="2026-06-30T00:00:00+00:00",
                since="2026-01-01T00:00:00+00:00",
            )
            packet = core.recall_packet(ctx, req, deadline_seconds=3.0)
            joined = " ".join(str(item.get("content", "")) for item in packet["items"])
            assert "JULY FUTURE SUMMARY SECRET" not in joined


def test_as_of_history_blocks_future_claims_and_current_keeps_pre_as_of_revision(tmp_path):
    """mode='history' + as_of refuses post-as_of claims, while mode='current' + as_of nominates the pre-as_of rev."""
    from scope_recall.core.retrieval import CandidateRef, SearchContext, SearchLimits
    from scope_recall.core.retrieval_hydration import RetrievalHydration

    with _open_core(tmp_path / "asof_fence") as (core, ctx, binding):
        ev = core.record_event(
            ctx,
            source_event(
                content="TEST orbital thruster alpha runs on xenon",
                source_event_key="TEST-asof-ev",
                occurred_at="2026-06-10T10:00:00+00:00",
            ),
            scope_id="TEST-scope",
        )
        ev_ref = ev.event_refs[0].ref
        with core.storage.write(ctx) as tx:
            c_multi_v1 = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "orbital thruster alpha",
                    "predicate": "propellant",
                    "value_text": "xenon_v1",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": ev_ref, "source_revision": 1, "quote": "orbital thruster alpha runs on xenon"}
                    ],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-06-12T10:00:00+00:00",
            )
            c_multi_v2 = tx.claims.append(
                "TEST-scope",
                dict(c_multi_v1.payload, value_text="krypton_v2_FUTURE"),
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-09-12T10:00:00+00:00",
                previous=c_multi_v1,
                advance_head=True,
            )
            c_future = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "orbital thruster alpha",
                    "predicate": "status",
                    "value_text": "JULY_FUTURE_CLAIM_SECRET",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [
                        {"source_ref": ev_ref, "source_revision": 1, "quote": "orbital thruster alpha runs on xenon"}
                    ],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-07-15T10:00:00+00:00",
            )

        hyd = RetrievalHydration()
        store = RetrievalStorage()
        hist_ctx = SearchContext(
            "orbital thruster alpha",
            "history",
            "2026-06-30T00:00:00+00:00",
            (),
            SearchLimits(max_items=8),
            core.clock.monotonic() + 5.0,
            "2026-12-01T00:00:00+00:00",
            ctx,
        )
        cur_ctx = SearchContext(
            "orbital thruster alpha propellant",
            "current",
            "2026-06-30T00:00:00+00:00",
            (),
            SearchLimits(max_items=8),
            core.clock.monotonic() + 5.0,
            "2026-12-01T00:00:00+00:00",
            ctx,
        )
        with core.storage.read(ctx) as tx:
            assert hyd.hydrate(tx, CandidateRef("claim", c_future.ref, 1, "claim_lexical", 1), hist_ctx) is None
            assert (
                hyd.hydrate(
                    tx, CandidateRef("claim", c_multi_v2.ref, c_multi_v2.revision, "claim_lexical", 1), hist_ctx
                )
                is None
            )
            nominated = store.claims(tx, cur_ctx, limit=8)
            matched = [c for c in nominated if c.ref == c_multi_v1.ref]
            assert matched and matched[0].revision == 1
            hydrated_v1 = hyd.hydrate(tx, matched[0], cur_ctx)
            assert hydrated_v1 is not None and "xenon_v1" in hydrated_v1.content


def test_overview_affinity_interrupt_fails_closed_even_with_nonempty_terms(tmp_path, monkeypatch):
    """SQLITE_INTERRUPT during _build_affinity_spec must fail closed for all queries, not allow unrelated decoys."""
    from scope_recall.core import overview_storage

    with _open_core(tmp_path / "aff_interrupt") as (core, ctx, binding):

        def interrupt_df(*args, **kwargs):
            exc = sqlite3.OperationalError("interrupted")
            exc.sqlite_errorcode = sqlite3.SQLITE_INTERRUPT
            raise exc

        monkeypatch.setattr(overview_storage, "cached_document_frequency", interrupt_df)
        with core.storage.read(ctx) as tx:
            spec = overview_storage._build_affinity_spec(tx, "阿特拉斯系统的架构决策", require_affinity=True)
            assert overview_storage._match_affinity("其他系统的架构决策", spec) is None
            assert overview_storage._match_affinity("阿特拉斯系统的架构决策", spec) is None


def test_mapped_index_collect_skips_saturated_locked_generation(tmp_path, monkeypatch):
    """A saturated locked generation stops consuming scan budget so older unlocked generations still collect."""
    idx_obj = vector_cache.MappedIndex(tmp_path / "vectors.sqlite3", 8)
    root = idx_obj.root
    root.mkdir(parents=True)
    locked_gen = "a" * 32
    older_gen = "c" * 32
    for idx in range(20):
        (root / f"{locked_gen}-{idx:064x}.raw.f32").write_bytes(b"x")
    for idx in range(4):
        (root / f"{older_gen}-{idx:064x}.raw.f32").write_bytes(b"y")
    real_unlink = Path.unlink

    def lock_gen_a(self, *args, **kwargs):
        if self.name.startswith(locked_gen + "-"):
            raise PermissionError("simulated Windows lock on active reader generation")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", lock_gen_a)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE vector_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("INSERT INTO vector_meta(key, value) VALUES('cache_generation', ?)", ("b" * 32,))
    db.execute("INSERT INTO vector_meta(key, value) VALUES('cache_collect_pending', '1')")
    pending = idx_obj._collect(db, max_files=4)
    assert pending is True
    assert list(root.glob(f"{older_gen}-*.raw.f32")) == []
    assert len(list(root.glob(f"{locked_gen}-*.raw.f32"))) == 20


def test_restore_fails_closed_when_capture_staging_cleanup_fails(tmp_path, monkeypatch):
    """Non-preserving restore must keep restore-required.json intact if capture-staging cleanup fails."""
    from scope_recall.core import restore

    with _open_core(tmp_path / "restore_staging_fail") as (core, ctx, binding):
        core.record_event(
            ctx, source_event(source_event_key="restore-k1", content="before restore"), scope_id="TEST-scope"
        )
        staging_dir = binding.data_directory / staging.STAGING_DIRECTORY
        staging_dir.mkdir(parents=True, exist_ok=True)
        (staging_dir / "stale.json").write_text('{"scope_id":"TEST-scope","body":{}}', encoding="utf-8")

        authority = restore.InstallationMaintenance(ctx)
        ledger_obj = restore.export_deletion_ledger(core.storage, authority)
        expected_sha = restore.ledger_digest(ledger_obj)
        restore.begin_restore(core.storage, authority, expected_ledger_sha256=expected_sha)

        def fail_clear_all(*args, **kwargs):
            raise PermissionError("simulated locked staging file")

        monkeypatch.setattr(staging, "clear_all", fail_clear_all)
        with pytest.raises(ContractError) as exc_info:
            restore.replay_deletion_ledger(core.storage, authority, ledger_obj)
        assert exc_info.value.code == "RESTORE_UNVERIFIED"
        assert exc_info.value.field == "staging_cleanup"
        assert restore.restore_pending(binding.data_directory) is True


def test_delete_staging_epoch_fence_and_empty_staging_fast_path(tmp_path, monkeypatch):
    """Delete skips forgotten_texts on empty staging, stamps survivors, and blocks stale unverified promotions."""
    from scope_recall.core import capture_inbox, delete_storage
    from scope_recall.runtime.backup_resources import BackupPrivacy

    with _open_core(tmp_path / "delete_epoch_fence") as (core, ctx, binding):
        r_keep = core.record_event(
            ctx, source_event(source_event_key="del-keep", content="keep-me-payload"), scope_id="TEST-scope"
        )
        r_del1 = core.record_event(
            ctx, source_event(source_event_key="del-1", content="secret-alpha-delete"), scope_id="TEST-scope"
        )
        r_del2 = core.record_event(
            ctx, source_event(source_event_key="del-2", content="secret-beta-delete"), scope_id="TEST-scope"
        )

        # Fast path: when capture-staging is absent, delete must not materialize deleted_text().
        called = {"forgotten": 0}
        real_deleted_text = delete_storage.deleted_text

        def spy_deleted_text(content):
            called["forgotten"] += 1
            return real_deleted_text(content)

        def _delete_event(ref: str, rev: int) -> None:
            req = {
                "protocol_version": "1.1",
                "target_refs": [ref],
                "mode": "delete",
                "expected_revisions": {ref: rev},
                "request_id": f"req-{ref[-8:]}",
            }
            with core.storage.write(ctx) as tx:
                targets = (tx.deletions.target(ref),)
                affected = tx.deletions.closure(targets, delete=True)
                tx.deletions.block(req, affected, now=core.clock.utc_now())

        monkeypatch.setattr(delete_storage, "deleted_text", spy_deleted_text)
        _delete_event(r_del1.event_refs[0].ref, r_del1.event_refs[0].revision)
        assert called["forgotten"] == 0

        # Now stage two real envelopes before a second deletion: one matching, one surviving.
        def _stage_body(ev_key: str, content: str):
            prepared = capture_inbox._prepared_ingress(source_event(source_event_key=ev_key, content=content), ctx)
            tok, body = capture_inbox._envelope(core.storage, ctx, prepared, "TEST-scope", None)
            body["entry_state_version"] = 0
            return tok, body

        tok_match, body_match = _stage_body("staged-match", "secret-beta-delete")
        tok_keep, body_keep = _stage_body("staged-keep", "completely unrelated survivor")
        with core.storage.read(ctx) as tx:
            epoch_before = tx.memory_epoch()
        assert staging.keep(
            binding.data_directory,
            core.storage.path,
            "TEST-scope",
            tok_match,
            body_match,
            staged_memory_epoch=epoch_before,
        )
        assert staging.keep(
            binding.data_directory,
            core.storage.path,
            "TEST-scope",
            tok_keep,
            body_keep,
            staged_memory_epoch=epoch_before,
        )
        _delete_event(r_del2.event_refs[0].ref, r_del2.event_refs[0].revision)
        assert called["forgotten"] >= 1

        remaining = staging.pending_paths(binding.data_directory, ("TEST-scope",), ctx.project_id, ctx.branch_id)
        assert len(remaining) == 1
        survivor_env = json.loads(staging.read(remaining[0]).decode("utf-8"))
        assert survivor_env["body"]["events"][0]["content"] == "completely unrelated survivor"
        assert survivor_env.get("checked_memory_epoch", 0) > epoch_before

        # Drop an unverified pre-delete envelope (staged_memory_epoch == epoch_before, no checked_memory_epoch).
        tok_stale, body_stale = _stage_body("staged-stale", "raced unverified envelope")
        assert staging.keep(
            binding.data_directory,
            core.storage.path,
            "TEST-scope",
            tok_stale,
            body_stale,
            staged_memory_epoch=epoch_before,
        )
        with closing(BackupPrivacy(core.storage.path)) as bp:
            assert bp.latest_delete_epoch("TEST-scope", ctx.project_id, ctx.branch_id) > epoch_before

        # Promote staged envelopes: checked survivor promotes, stale unverified envelope is dropped (not enqueued).
        capture_inbox._promote_staged(
            core.storage, core.clock, ctx, lambda _host_scope: ctx.allowed_scope_ids, 8, core.clock.monotonic() + 5.0
        )
        with core.storage.read(ctx) as tx:
            rows = tx._check().execute("SELECT payload_json FROM capture_inbox").fetchall()
        enqueued_contents = [json.loads(r[0])["events"][0]["content"] for r in rows]
        assert "completely unrelated survivor" in enqueued_contents
        assert "raced unverified envelope" not in enqueued_contents
        assert r_keep.event_refs[0].ref is not None


def test_source_session_index_present_requires_claim_suppressed_partition(tmp_path):
    """source_session_index_present must report False when claim_suppressed_partition is missing."""
    from scope_recall.core import schema

    with _open_core(tmp_path / "idx_check") as (core, ctx, binding):
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            assert schema.source_session_index_present(conn) is True
            conn.execute("DROP INDEX claim_suppressed_partition")
            assert schema.source_session_index_present(conn) is False


def test_prepare_embed_group_retires_superseded_source_without_halting_worker(tmp_path):
    """A superseded source queued for embedding must retire cleanly instead of raising VERSION_CONFLICT."""
    with _open_core(tmp_path / "embed_superseded") as (core, ctx, binding):
        rec = core.record_event(
            ctx,
            source_event(source_event_key="sup-k1", source_revision=1, content="original revision"),
            scope_id="TEST-scope",
        )
        src = rec.event_refs[0]
        core.record_event(
            ctx,
            source_event(source_event_key="sup-k1", source_revision=2, content="revised replacement"),
            scope_id="TEST-scope",
        )
        # Re-activate an embed item targeting the superseded revision 1 to simulate an in-flight race.
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "INSERT INTO work_items("
                "work_type,subject_ref,subject_revision,scope_id,project_id,branch_id,"
                "state,attempt,available_at) "
                "VALUES('embed',?,1,'TEST-scope',?,?,'pending',0,'2026-01-01T00:00:00Z') "
                "ON CONFLICT(work_type,subject_ref,subject_revision) "
                "DO UPDATE SET state='pending',last_error_code=NULL,available_at='2026-01-01T00:00:00Z'",
                (src.ref, ctx.project_id, ctx.branch_id),
            )
        embed_port = SimpleNamespace(
            prepare_source=lambda source, *, remaining_seconds: [0.1] * 8,
            publish_source=lambda prepared, **kwargs: None,
        )
        receipt = worker.drain_worker(
            core.storage,
            core.clock,
            ctx,
            config=worker.WorkerConfig(owner_id="TEST-worker", max_items=8),
            embed=embed_port,
            remaining_seconds=10.0,
        )
        assert receipt.processed >= 1
        with core.storage.read(ctx) as tx:
            row = (
                tx._check()
                .execute(
                    "SELECT state, last_error_code FROM work_items "
                    "WHERE work_type='embed' AND subject_ref=? AND subject_revision=1",
                    (src.ref,),
                )
                .fetchone()
            )
        assert row is not None
        assert row[0] == "obsolete"
        assert row[1] == "authority_revoked"


def test_observation_manifest_non_span_source_deletion_and_private_mode(tmp_path):
    """Deleting or hiding a non-span source listed in observations.manifest_json must delete/block the observation."""
    from scope_recall.core import private

    with _open_core(tmp_path / "obs_manifest") as (core, ctx, binding):
        r1 = core.record_event(
            ctx,
            source_event(
                source_event_key="obs-k1", content="session one evidence alpha", occurred_at="2026-05-01T10:00:00Z"
            ),
            scope_id="TEST-scope",
        )
        ctx2 = _ctx(binding, session_id="obs-sess-2")
        r2 = core.record_event(
            ctx2,
            source_event(
                source_event_key="obs-k2",
                content="session two manifest-only beta",
                occurred_at="2026-05-10T10:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        s1, s2 = r1.event_refs[0], r2.event_refs[0]
        with core.storage.write(ctx) as tx:
            obs = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "observation",
                    "subject": "user:tester",
                    "predicate": "workflow_pattern",
                    "value_text": "Prefers clean incremental rollouts",
                    "conditions": [],
                    "statement_kind": "assertion",
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [{"source_ref": s1.ref, "source_revision": s1.revision, "quote": "alpha"}],
                },
                Qualification("active", "derived_summary", "reflection_published"),
                recorded_at="2026-05-11T00:00:00Z",
            )
            manifest = [
                {"ref": s1.ref, "revision": s1.revision},
                {"ref": s2.ref, "revision": s2.revision},
            ]
            tx._check(write=True).execute(
                "INSERT INTO observations(claim_ref,claim_revision,manifest_json,signature,confirmed) "
                "VALUES(?,?,?,?,0)",
                (obs.ref, obs.revision, json.dumps(manifest), "sig-1"),
            )
            # Private interval covering only s2's session (not s1!) must still block the observation.
            intervals = (
                {
                    "mode": "full",
                    "target_kind": "session",
                    "session_id": "obs-sess-2",
                    "project_path": None,
                },
            )
            assert private.claim_blocked(tx, intervals, obs) is True

        # Deleting s2 (manifest-only, not in evidence_spans) must include the observation in deletion closure.
        req = {
            "protocol_version": "1.1",
            "target_refs": [s2.ref],
            "mode": "delete",
            "expected_revisions": {s2.ref: s2.revision},
            "request_id": "req-obs-del",
        }
        with core.storage.write(ctx) as tx:
            affected = tx.deletions.closure((tx.deletions.target(s2.ref),), delete=True)
            assert any(t.kind == "claim" and t.ref == obs.ref for t in affected)
            op = tx.deletions.block(req, affected, now=core.clock.utc_now())
            tx.deletions.purge_sqlite(op)
        with core.storage.read(ctx) as tx:
            assert tx.claims.version(obs.ref, obs.revision) is None


def test_embedding_models_timeout_wrapping_and_metered_post_settle_floor(tmp_path, monkeypatch):
    """provider_hold_until timeout maps cleanly to AuxiliaryModelError, and metered_post settles with >=1s floor."""
    from scope_recall.runtime import embedding_models, models

    fake_ledger = SimpleNamespace(
        provider_hold_until=lambda model, deadline=None: (_ for _ in ()).throw(TimeoutError("busy")),
        reserve=lambda *a, **k: 1,
        finish_embedding=lambda *a, **k: "settled",
    )
    route = embedding_models.EmbeddingRouteConfig(
        model="text-embedding-3-small",
        dimensions=8,
        endpoint="http://127.0.0.1:18999/v1/embeddings",
        dialect="openai",
        credential_env=None,
    )
    adapter = embedding_models.GeminiEmbeddingAdapter(route, ledger=fake_ledger, transport=SimpleNamespace())
    with pytest.raises(AuxiliaryModelError) as exc_info:
        adapter._send(b"{}", time.monotonic() + 2.0, SimpleNamespace(), lambda payload: payload)
    assert exc_info.value.error_type == "budget_unavailable"
    assert exc_info.value.request_not_sent is True

    # metered_post settle floor: even if HTTP consumes the entire deadline, _settle still receives >= 1.0s.
    settle_seen: list[float] = []
    fake_now = [100.0]

    def fake_monotonic():
        return fake_now[0]

    class _SlowTransport:
        def post(self, endpoint, *, body, headers, timeout_seconds, max_response_bytes):
            fake_now[0] = 106.0
            return 200, b'{"usage":{"prompt_tokens":10,"completion_tokens":5},"ok":true}'

    def fake_settle(request_id, status, usage, *, timeout_seconds):
        settle_seen.append(timeout_seconds)
        return "settled"

    monkeypatch.setattr(models.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(models, "require_outbound", lambda: None)
    body = models.metered_post(
        ledger=SimpleNamespace(reserve=lambda *a, **k: 7),
        settle=fake_settle,
        model="gpt-4o-mini",
        body=b"{}",
        reserved_input=10,
        reserved_output=0,
        deadline=105.0,
        transport=_SlowTransport(),
        endpoint="https://api.example.invalid/v1/chat/completions",
        headers={},
        max_response_bytes=4096,
        read_usage=lambda payload: {"promptTokenCount": 10},
        read_result=lambda payload: payload,
    )
    assert body["ok"] is True
    assert settle_seen and settle_seen[0] >= 1.0


def test_recall_packet_budget_item_cap_and_overflow_guard(tmp_path):
    """RecallPacketCompiler folds budget_item_cap and caps/guards overflow gaps within budget."""
    from scope_recall.core import recall_overflow, recall_packet
    from scope_recall.core.retrieval import RetrievalResult

    assert "budget_item_cap" in recall_packet._BARE_MARKER_PREFIXES

    with _open_core(tmp_path / "packet_overflow") as (core, ctx, binding):
        core.record_event(
            ctx, source_event(source_event_key="pkt-1", content="alpha fact about budget guard"), scope_id="TEST-scope"
        )
        search = SearchContext(
            "alpha",
            "auto",
            None,
            (),
            SearchLimits(budget_tokens=128),
            core.clock.monotonic() + 5.0,
            "2026-12-01T00:00:00+00:00",
            ctx,
        )
        base = RetrievalResult(
            candidates=(),
            items=(),
            memory_epoch=1,
            gaps=("budget_item_cap:detail",),
            coverage="complete_for_query",
        )
        packet = core.recall_packet_compiler.compile(search, base, core.storage)
        assert "budget_item_cap" in packet["gaps"]

        # _with_overflow_gaps must enforce <= 16 public gaps and sync status/coverage when new gaps appear.
        overflow_packet = {
            "status": "ok",
            "coverage": "complete_for_query",
            "items": [],
            "gaps": [f"gap_{i}" for i in range(16)],
            "unmet_needs": [],
        }
        updated = recall_overflow._with_overflow_gaps(
            overflow_packet, [*overflow_packet["gaps"], "superseded_evidence"]
        )
        assert len(updated["gaps"]) <= 16
        assert updated["status"] == "partial"
        assert updated["coverage"] == "partial"


def test_recall_channels_tx_cache_and_release_fence_unavailable_status(tmp_path, monkeypatch):
    """_corpus_term_stats uses Transaction.knows/remembers cleanly; release-fence timeout yields unavailable."""
    from scope_recall.core import recall_channels

    from tests.v11_support import recall_request

    with _open_core(tmp_path / "channels_fence") as (core, ctx, binding):
        core.record_event(
            ctx,
            source_event(source_event_key="chan-1", content="titanium alloy chassis specification"),
            scope_id="TEST-scope",
        )
        with core.storage.read(ctx) as tx:
            stats1 = recall_channels._corpus_term_stats(tx, "titanium alloy chassis")
            stats2 = recall_channels._corpus_term_stats(tx, "titanium alloy chassis")
            assert stats1 == stats2
            assert isinstance(stats1[0], dict)
            assert stats1[1] >= 1

        # Simulate release-fence read timeout -> status must be "unavailable" (never "no_match").
        real_read = core.storage.read
        calls = {"n": 0}

        def timeout_on_recheck(context, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] >= 3:
                raise TimeoutError("release fence timeout")
            return real_read(context, *args, **kwargs)

        monkeypatch.setattr(core.storage, "read", timeout_on_recheck)
        packet = core.recall_packet(
            ctx,
            recall_request(query="titanium alloy chassis", mode="current", budget_tokens=1024),
        )
        assert packet["status"] == "unavailable"


def test_as_of_live_modes_temporal_fences_and_extreme_dates(tmp_path):
    """as_of in LIVE_MODES preserves pre-as_of revisions, rejects post-as_of supersessions, handles extremes."""
    from scope_recall.core import overview_storage, recall_scope, retrieval_storage

    from tests.v11_support import recall_request

    with _open_core(tmp_path / "as_of_fences") as (core, ctx, binding):
        r1 = core.record_event(
            ctx,
            source_event(
                source_event_key="coolant-k1",
                source_revision=1,
                content="reactor coolant target is helium_v1",
                occurred_at="2026-03-01T10:00:00Z",
                recorded_at="2026-03-01T10:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "UPDATE source_events SET recorded_at='2026-03-01T10:00:00+00:00' "
                "WHERE event_id=? AND source_revision=1",
                (r1.event_refs[0].ref,),
            )
        # Supersede in June 2026 with source_revision=2 on the same source_event_key.
        core.record_event(
            ctx,
            source_event(
                source_event_key="coolant-k1",
                source_revision=2,
                content="reactor coolant target is sodium_v2",
                occurred_at="2026-06-01T10:00:00Z",
                recorded_at="2026-06-01T10:00:00Z",
            ),
            scope_id="TEST-scope",
        )
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "UPDATE source_events SET recorded_at='2026-06-01T10:00:00+00:00' "
                "WHERE event_id=? AND source_revision=2",
                (r1.event_refs[0].ref,),
            )

        # Querying current mode as_of April 2026 must still see helium_v1 and never sodium_v2.
        pkt_april = core.recall_packet(
            ctx,
            recall_request(
                query="reactor coolant target",
                mode="current",
                as_of="2026-04-01T00:00:00Z",
                budget_tokens=2048,
            ),
        )
        april_text = " ".join(str(item.get("content", "")) for item in pkt_april["items"])
        assert "helium_v1" in april_text
        assert "sodium_v2" not in april_text

        # Querying current mode as_of July 2026 must see sodium_v2 and NOT helium_v1.
        pkt_july = core.recall_packet(
            ctx,
            recall_request(
                query="reactor coolant target",
                mode="current",
                as_of="2026-07-01T00:00:00Z",
                budget_tokens=2048,
            ),
        )
        july_text = " ".join(str(item.get("content", "")) for item in pkt_july["items"])
        assert "sodium_v2" in july_text
        assert "helium_v1" not in july_text

        # Extreme dates must not trigger OverflowError in scope/storage/overview helpers.
        assert retrieval_storage._sql_utc_bound("9999-12-31T23:59:59Z", inclusive_upper=True) is not None
        assert overview_storage._iso_sql_upper(datetime(9999, 12, 31, 23, 59, 59, tzinfo=UTC)) is not None
        assert overview_storage._safe_sub_days(datetime(1, 1, 1, tzinfo=UTC), 30) is not None
        assert recall_scope.query_time("yesterday", now="0001-01-01T00:00:00Z", zone=UTC) is None
        assert recall_scope.query_time("today", now="9999-12-31T23:59:59Z", zone=UTC) is not None


def test_recheck_candidate_blocks_suppressed_claim_and_brief_clears_notice_on_upgrade(tmp_path):
    """_recheck_candidate drops suppressed claims in current mode; mark_delivered resets notice on upgrade."""
    from scope_recall.core import recall_packet, session_brief
    from scope_recall.core.retrieval import CandidateRef, RetrievalResult, RetrievedObject

    with _open_core(tmp_path / "recheck_brief") as (core, ctx, binding):
        rec = core.record_event(
            ctx,
            source_event(source_event_key="recheck-1", content="orbital docking lock engaged"),
            scope_id="TEST-scope",
        )
        src = rec.event_refs[0]
        with core.storage.write(ctx) as tx:
            clm = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "orbital docking",
                    "predicate": "state",
                    "value_text": "locked",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [{"source_ref": src.ref, "source_revision": src.revision, "quote": "orbital"}],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-06-01T00:00:00+00:00",
            )
            tx._check(write=True).execute("UPDATE claims SET suppressed=1 WHERE claim_id=?", (clm.ref,))

        cand = CandidateRef("claim", clm.ref, clm.revision, "claim_lexical", 1)
        obj = RetrievedObject(
            ref=clm.ref,
            revision=clm.revision,
            kind="claim",
            content="orbital docking: state = locked",
            origin="direct_report",
            temporal_status="current",
            applicability="general",
            evidence_refs=(f"{src.ref}@{src.revision}",),
            basis="direct_report",
            expandable=False,
        )
        search = SearchContext(
            "orbital docking",
            "current",
            None,
            (),
            SearchLimits(),
            core.clock.monotonic() + 5.0,
            "2026-06-02T00:00:00+00:00",
            ctx,
        )
        draft = recall_packet._Draft(search, RetrievalResult(candidates=(cand,), items=(obj,), memory_epoch=1), 1)
        with core.storage.read(ctx) as tx:
            assert core.recall_packet_compiler._recheck_candidate(tx, draft, cand, obj) is None

        # mark_delivered upgrading from clue -> full must reset notice_marker=NULL.
        with core.storage.write(ctx) as tx:
            session_brief.mark_delivered(
                tx,
                ctx,
                [{"kind": "claim", "ref": clm.ref, "revision": clm.revision}],
                "2026-06-02T00:00:00Z",
                0,
                outline=True,
            )
            tx._check(write=True).execute(
                "UPDATE session_brief_injections SET notice_marker='old-notice' WHERE session_id=?",
                (ctx.session_id,),
            )
            session_brief.mark_delivered(
                tx,
                ctx,
                [{"kind": "claim", "ref": clm.ref, "revision": clm.revision}],
                "2026-06-02T00:01:00Z",
                0,
                outline=False,
            )
            marker = (
                tx._check()
                .execute("SELECT notice_marker FROM session_brief_injections WHERE session_id=?", (ctx.session_id,))
                .fetchone()[0]
            )
        assert marker is None


def test_recall_log_writer_preserves_health_on_read_error_and_persists_close_drops(tmp_path, monkeypatch):
    """Transient OSError reading recall.health.json must not zero counters; close() persists dropped items."""
    from scope_recall.core import recall_log_writer

    db_path = tmp_path / "recall.sqlite3"
    health_path = db_path.with_suffix(".health.json")
    health_path.write_text(
        json.dumps(
            {
                "written": 42,
                "dropped_full": 1,
                "write_failures": 0,
                "queued": 0,
                "loss_tracking_since": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )

    real_read_bytes = Path.read_bytes

    def fail_health_read(self):
        if self.name == health_path.name:
            raise PermissionError("simulated AV lock")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", fail_health_read)
    assert recall_log_writer._read_health_for_update(health_path) is None
    monkeypatch.setattr(Path, "read_bytes", real_read_bytes)

    writer = RecallLogWriter(RecallLogStore(db_path, LogPolicy()))
    try:
        writer.written += 3
        monkeypatch.setattr(Path, "read_bytes", fail_health_read)
        writer._persist_health()
        monkeypatch.setattr(Path, "read_bytes", real_read_bytes)
        preserved = json.loads(health_path.read_text(encoding="utf-8"))
        assert preserved["written"] == 42
        assert preserved["loss_tracking_since"] == "2026-01-01T00:00:00Z"

        # Now allow read and persist, confirming incremental delta + loss_tracking_since preservation.
        writer._persist_health()
        updated = json.loads(health_path.read_text(encoding="utf-8"))
        assert updated["written"] == 45
        assert updated["loss_tracking_since"] == "2026-01-01T00:00:00Z"
    finally:
        writer.close()


def test_network_path_classifier_codex_compaction_and_remote_client_guards(tmp_path):
    """Network path classifier, Codex compaction sequence reset, and remote_client refusal/type guards hold."""
    from scope_recall.adapters.clients import local_endpoint, native_binding
    from scope_recall.adapters.shared_entries import is_remote_network_path_str

    # Network path classification: reject mixed-slash UNC & device paths, allow local extended drive paths.
    assert is_remote_network_path_str(r"\\server\share\sessions") is True
    assert is_remote_network_path_str(r"/\server\share\sessions") is True
    assert is_remote_network_path_str(r"\/server/share/sessions") is True
    assert is_remote_network_path_str(r"\\.\PhysicalDrive0") is True
    assert is_remote_network_path_str(r"\\?\UNC\server\share\sessions") is True
    assert is_remote_network_path_str(r"\\?\C:\Users\demo\sessions") is False

    # Codex post-compaction history_sequence reset to 1 must be accepted.
    def _user_row(msg_id: str, turn_id: str, seq: int, text: str) -> dict:
        return {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "id": msg_id,
                "content": [{"type": "input_text", "text": text}],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "content_item_kinds": ["user.text"],
                    "content_item_metadata": [{"provenance": {"type": "user"}}],
                },
            },
            "metadata": {
                "history_sequence": seq,
                "user_input_order": 0,
                "client_authored": False,
                "retained_source": {
                    "complete": True,
                    "revision": "rev-1",
                    "id": {"message_id": msg_id, "turn_id": turn_id, "role": "user"},
                },
            },
        }

    rows = [
        _user_row("m1", "t1", 1, "turn 1"),
        {"type": "response_item", "payload": {"type": "compaction"}},
        _user_row("m2", "t2", 1, "post-compact turn"),
    ]
    latest = native_binding._latest_checked(rows)
    assert latest[0] == "m2"
    assert latest[3] == 1
    assert latest[5] == "post-compact turn"

    # KeptRecaller.__call__ must discard handler if close() runs while a recall is in-flight.

    @dataclass
    class _FakeDiag:
        capability_gaps: tuple[str, ...] = ()
        recall_vectors: bool = False

    discarded = {"count": 0}
    recaller = local_endpoint.KeptRecaller(
        lambda: SimpleNamespace(
            resident_recall_for=lambda *a, **k: setattr(recaller, "_closed", True) or {"ok": True},
            diagnostics=_FakeDiag(),
            runtime_ready=True,
            close=lambda: discarded.__setitem__("count", discarded["count"] + 1),
        ),
        lambda: ("stamp",),
    )
    res = recaller({"prompt": "hi"}, (), (), 5.0)
    assert res is not None
    assert recaller._handler is None

    # remote_client.hermes_tool must return ACCESS_DENIED JSON when precheck refuses and guard non-dict results.
    monkeypatch = pytest.MonkeyPatch()
    try:
        cfg = {
            "url": "http://127.0.0.1:18999",
            "token_file": str(tmp_path / "tok"),
            "state_dir": tmp_path / "remote_state",
        }
        monkeypatch.setattr(remote_client, "_server_away", lambda *a, **k: False)
        monkeypatch.setattr(remote_client, "_hermes_checked", lambda *a, **k: {"_refused": True})
        denied = remote_client.hermes_tool(cfg, "recall", {"query": "x"}, {"scope-recall/hermes": {"session_id": "s1"}})
        assert denied is not None
        assert json.loads(denied) == {"error": "ACCESS_DENIED"}

        # Non-dict result payload must return None cleanly instead of raising AttributeError.
        monkeypatch.setattr(remote_client, "_hermes_checked", lambda *a, **k: {"session_id": "s1"})
        monkeypatch.setattr(remote_client, "_post", lambda *a, **k: {"result": "not-a-dict"})
        assert (
            remote_client.hermes_tool(cfg, "recall", {"query": "x"}, {"scope-recall/hermes": {"session_id": "s1"}})
            is None
        )
    finally:
        monkeypatch.undo()


def test_windows_extended_drive_prefix_normalization_and_overlap(tmp_path):
    """Extended drive prefixes normalize identically to normal paths for boundary checks and Codex hooks."""
    from scope_recall.adapters import shared_entries

    if os.name == "nt":
        resolved = tmp_path.resolve()
        ext = Path("\\\\?\\" + str(resolved))
        assert shared_entries.strip_extended_drive_prefix(ext) == resolved
        assert shared_entries._paths_overlap(ext, resolved) is True
        assert shared_entries._paths_overlap(resolved, ext) is True
        with pytest.raises(shared_entries.HermesIdentityError):
            shared_entries.validated_sessions_root_input("\\\\?\\" + str(Path.home().resolve()))
    # Non-ASCII drive letters must never bypass extended path rejection.
    assert shared_entries.is_remote_network_path_str("\\\\?\\\u03b1:\\sessions") is True


def test_mcp_server_concurrent_hot_reload_pins_active_core_and_closes_outside_lock(tmp_path):
    """Concurrent MCP hot-reload must keep an in-flight tool's core alive until that tool exits."""
    from scope_recall.adapters.clients.mcp_server import CodexMCPServer

    closed: list[str] = []
    t1_in_flight = threading.Event()
    t1_release = threading.Event()
    saw_closed_midflight: list[bool] = []

    def _fake_core(tag: str):
        return SimpleNamespace(
            tag=tag,
            storage=SimpleNamespace(binding=f"bind-{tag}"),
            recall_diagnostics=SimpleNamespace(close=lambda timeout=1.0: closed.append(tag)),
        )

    server = CodexMCPServer.__new__(CodexMCPServer)
    server._binding_lock = threading.RLock()
    server._active_lease = threading.local()
    server._inflight_cores = {}
    server._retired_pending = {}
    server._owns_core = True
    server._owns_host_runtime = False
    server._host_runtime = None
    server._core = _fake_core("A")

    def simulate_swap(new_tag: str) -> None:
        to_close: list[tuple] = []
        with server._binding_lock:
            old_core = server._core
            old_key = id(old_core)
            server._core = _fake_core(new_tag)
            to_close.extend(server._pin_current_core_locked())
            if server._inflight_cores.get(old_key, 0) > 0:
                server._retired_pending[old_key] = (None, old_core)
            else:
                to_close.append((None, old_core))
        for rt, core in to_close:
            server._close_retired(rt, core)

    def tool_one():
        simulate_swap("B")
        t1_in_flight.set()
        t1_release.wait(2.0)
        saw_closed_midflight.append(server.core.tag in closed)
        return server.core.tag

    def tool_two():
        simulate_swap("C")
        return server.core.tag

    wrapped_one = server._leased_tool(tool_one)
    wrapped_two = server._leased_tool(tool_two)

    t1_result: list[str] = []
    th1 = threading.Thread(target=lambda: t1_result.append(wrapped_one()))
    th1.start()
    assert t1_in_flight.wait(2.0)
    assert "A" in closed  # Old A had 0 readers after T1 swapped to B.
    assert wrapped_two() == "C"
    assert "B" not in closed  # B is still pinned by T1!
    t1_release.set()
    th1.join(timeout=2.0)
    assert t1_result == ["B"]
    assert saw_closed_midflight == [False]
    assert "B" in closed  # Retired B closes immediately once T1 exits.


def test_remote_client_flush_trims_partial_record_even_on_retry(tmp_path, monkeypatch):
    """_flush_post_loop must trim acknowledged record lines before returning None on retry=True."""
    spool_item = tmp_path / "spool-1.json"
    spool_body = {
        "payload": {"session_id": "s1"},
        "record": {"start": 0, "lines": [[10, "line-1"], [20, "line-2"]]},
    }
    spool_item.write_text(json.dumps(spool_body), encoding="utf-8")
    trimmed: list[dict] = []

    def fake_pending(config, item, kept, answer):
        trimmed.append(answer)
        return True

    monkeypatch.setattr(remote_client, "_post", lambda *a, **k: {"through": 10, "retry": True})
    monkeypatch.setattr(remote_client, "_flush_record_pending", fake_pending)
    cfg = {"host": "minimax-code", "state_dir": tmp_path}
    res = remote_client._flush_post_loop(cfg, spool_item, spool_body, "s1", None, 5.0)
    assert res is None
    assert len(trimmed) == 1 and trimmed[0]["through"] == 10


def test_embed_entries_blocked_and_read_members_tolerate_superseded_claim_source(tmp_path):
    """_embed_entries_blocked and _read_embed_members must not crash when a claim's evidence source was revoked."""

    with _open_core(tmp_path / "embed_live_guard") as (core, ctx, binding):
        rec = core.record_event(
            ctx,
            source_event(source_event_key="emb-s1", source_revision=1, content="initial source"),
            scope_id="TEST-scope",
        )
        src = rec.event_refs[0]
        with core.storage.write(ctx) as tx:
            clm = tx.claims.append(
                "TEST-scope",
                {
                    "kind": "fact",
                    "subject": "alpha",
                    "predicate": "state",
                    "value_text": "initial",
                    "conditions": [],
                    "valid_from": None,
                    "valid_to": None,
                    "evidence_spans": [{"source_ref": src.ref, "source_revision": 1, "quote": "initial"}],
                },
                Qualification("active", "direct_report", "test"),
                recorded_at="2026-06-01T00:00:00Z",
            )
            # Delete the underlying source so tx.claims.live_sources raises SOURCE_MISSING/ACCESS_DENIED.
            req = {
                "protocol_version": "1.1",
                "target_refs": [src.ref],
                "mode": "delete",
                "expected_revisions": {src.ref: 1},
                "request_id": "req-del-s1",
            }
            tx.deletions.block(req, (tx.deletions.target(src.ref),), now=core.clock.utc_now())

        assert worker_projection._embed_entries_blocked(core.storage, ctx, (clm,), "claim") is True
        fake_item = SimpleNamespace(
            work_id=1, subject_ref=clm.ref, subject_revision=clm.revision, scope_id="TEST-scope"
        )
        with core.storage.read(ctx) as tx:
            members, prepared, fences = worker_projection._read_embed_members(
                tx, [fake_item], "claim", {(clm.ref, clm.revision): [0.1]}
            )
        assert members == [] and prepared == [] and fences == {}


def test_overview_discrete_windows_exclude_gaps_and_lexical_seed_focus_activates(tmp_path):
    """Discrete overview windows must isolate requested periods; _lexical_seed_focus reads Transaction.remembers."""
    from scope_recall.core import overview_storage, recall, recall_scope

    # 1. Discrete windows spanning > 12 months (2024-01 and 2026-06) must never leak gap months or collide labels.
    w1 = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2024, 2, 1, tzinfo=UTC))
    w2 = (datetime(2026, 6, 1, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC))
    buckets = overview_storage._discrete_window_buckets((w1, w2), zone=UTC)
    assert 2 <= len(buckets) <= 12
    assert len({b[0] for b in buckets}) == len(buckets)
    for _lbl, b_start, b_end in buckets:
        in_w1 = b_start >= "2024-01-01T00:00:00" and b_end <= "2024-02-01T00:00:00"
        in_w2 = b_start >= "2026-06-01T00:00:00" and b_end <= "2026-07-01T00:00:00"
        assert in_w1 or in_w2
    assert any(b[1].startswith("2024-01") for b in buckets)
    assert any(b[1].startswith("2026-06") for b in buckets)
    where_sql, where_params = overview_storage._bucket_where_sql("occ", buckets)
    assert " OR " in where_sql and len(where_params) == 2 * len(buckets)
    case_sql, case_params = overview_storage._bucket_case_sql("occ", buckets)
    assert "ELSE -1 END" in case_sql and len(case_params) == 2 * len(buckets)

    # 2. Chinese relative year-month must not misparse quantifier digits like "去年9月3个方案" as Sept 3.
    qt = recall_scope.query_time("去年9月3个方案怎么样", now="2026-06-01T00:00:00Z", zone=UTC, include_broad=True)
    assert qt is not None
    assert qt.windows == (("2025-09-01T00:00:00.000000Z", "2025-10-01T00:00:00.000000Z"),)

    # 3. _lexical_seed_focus must recognize Transaction.remembers (@property -> bool) cleanly.
    with _open_core(tmp_path / "seed_focus") as (core, ctx, binding):
        with core.storage.read(ctx) as tx:
            assert tx.remembers is True
            focus = recall._lexical_seed_focus(tx, "orbital thruster alpha", remaining=2.0)
            assert "orbital" in focus


def test_capped_lexical_stops_when_untruncated_and_preserves_hits_on_tight_deadline(tmp_path):
    """_execute_capped_lexical runs once on sparse matches and preserves rows if expansion hits deadline."""

    with _open_core(tmp_path / "capped_lex") as (core, ctx, binding):
        core.record_event(
            ctx,
            source_event(source_event_key="lex-1", content="rare_quasar_token calibration notes"),
            scope_id="TEST-scope",
        )
        with core.storage.read(ctx) as tx:
            conn = tx._check()
            exec_calls = {"n": 0}
            real_execute = conn.execute

            class _CountingConn:
                def execute(self, sql, params=()):
                    exec_calls["n"] += 1
                    return real_execute(sql, params)

            # Force corpus_size > initial_cap (5000 > 512) with remaining=0.01s: sparse 1-row hit must NOT widen
            # or throw TimeoutError!
            spec = retrieval_storage._LexicalCapSpec(
                limit=16,
                corpus_size=5000,
                initial_cap=512,
                unbounded_tail=True,
                bilateral=False,
                multi_spelling=False,
            )
            term_id = conn.execute("SELECT term_id FROM lexical_terms WHERE term='rare_quasar_token'").fetchone()[0]
            rows = retrieval_storage._execute_capped_lexical(
                _CountingConn(),
                query_parts=(
                    "p.term_id",
                    "",
                    "SELECT source_id,term_id FROM lexical_postings WHERE term_id IN (?)",
                    "?",
                    "",
                    "",
                    "",
                    "",
                    "m.hits DESC, m.source_id DESC",
                    "",
                ),
                base_params=((term_id,), ("TEST-scope", ctx.project_id, ctx.branch_id)),
                spec=spec,
                remaining=lambda: 0.01,
            )
            assert len(rows) == 1
            assert exec_calls["n"] == 1


def test_disaster_recovery_replay_does_not_stamp_checked_epoch_on_absent_event(tmp_path):
    """Replaying a delete for an event absent in an older snapshot must not stamp checked_memory_epoch on staging."""

    with _open_core(tmp_path / "dr_no_stamp") as (core, ctx, binding):
        prepared = capture_inbox._prepared_ingress(
            source_event(source_event_key="dr-staged", content="sensitive post-snapshot payload"), ctx
        )
        tok, body = capture_inbox._envelope(core.storage, ctx, prepared, "TEST-scope", None)
        body["entry_state_version"] = 0
        assert staging.keep(binding.data_directory, core.storage.path, "TEST-scope", tok, body, staged_memory_epoch=2)
        # Replay a delete for an event that does not exist in this snapshot (absent in source_events).
        req = {
            "protocol_version": "1.1",
            "target_refs": ["event-absent-in-snapshot"],
            "mode": "delete",
            "expected_revisions": {"event-absent-in-snapshot": 1},
            "request_id": "req-dr-absent",
        }
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET memory_epoch=10 WHERE singleton=1")
            absent_target = DeleteTarget(
                "event", "event-absent-in-snapshot", 1, "TEST-scope", ctx.project_id, ctx.branch_id
            )
            tx.deletions.block(req, (absent_target,), now=core.clock.utc_now())

        remaining = staging.pending_paths(binding.data_directory, ("TEST-scope",), ctx.project_id, ctx.branch_id)
        assert len(remaining) == 1
        env = json.loads(staging.read(remaining[0]).decode("utf-8"))
        # Must NOT have checked_memory_epoch stamped, so _promote_staged and BackupPrivacy fail closed!
        assert "checked_memory_epoch" not in env
        capture_inbox._promote_staged(
            core.storage, core.clock, ctx, lambda _hs: ctx.allowed_scope_ids, 8, core.clock.monotonic() + 5.0
        )
        with core.storage.read(ctx) as tx:
            assert tx._check().execute("SELECT COUNT(*) FROM capture_inbox").fetchone()[0] == 0


def test_checked_memory_epoch_refuses_gap_skipping(tmp_path):
    """Later intact delete must not stamp checked_memory_epoch past an earlier unverified delete."""

    with _open_core(tmp_path / "gap_skip") as (core, ctx, binding):
        ev2 = core.record_event(
            ctx, source_event(source_event_key="k-2", content="beta payload"), scope_id="TEST-scope"
        )
        prepared = capture_inbox._prepared_ingress(
            source_event(source_event_key="staged-unrelated", content="unrelated surviving payload"), ctx
        )
        tok, body = capture_inbox._envelope(core.storage, ctx, prepared, "TEST-scope", None)
        body["entry_state_version"] = 0
        assert staging.keep(binding.data_directory, core.storage.path, "TEST-scope", tok, body, staged_memory_epoch=5)

        # Op1 (epoch 7): target is absent -> all_events_intact=False -> does NOT stamp epoch 7.
        req1 = {
            "protocol_version": "1.1",
            "target_refs": ["event-absent-op1"],
            "mode": "delete",
            "expected_revisions": {"event-absent-op1": 1},
            "request_id": "req-gap-op1",
        }
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET memory_epoch=6 WHERE singleton=1")
            t1 = DeleteTarget("event", "event-absent-op1", 1, "TEST-scope", ctx.project_id, ctx.branch_id)
            tx.deletions.block(req1, (t1,), now=core.clock.utc_now())

        # Op2 (epoch 9): intact delete on ev2 -> min_prior_epoch=7 > prior_checked(5), MUST NOT stamp 9!
        req2 = {
            "protocol_version": "1.1",
            "target_refs": [ev2.event_refs[0].ref],
            "mode": "delete",
            "expected_revisions": {ev2.event_refs[0].ref: 1},
            "request_id": "req-gap-op2",
        }
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET memory_epoch=8 WHERE singleton=1")
            t2 = DeleteTarget("event", ev2.event_refs[0].ref, 1, "TEST-scope", ctx.project_id, ctx.branch_id)
            tx.deletions.block(req2, (t2,), now=core.clock.utc_now())

        remaining = staging.pending_paths(binding.data_directory, ("TEST-scope",), ctx.project_id, ctx.branch_id)
        assert len(remaining) == 1
        env = json.loads(staging.read(remaining[0]).decode("utf-8"))
        assert "checked_memory_epoch" not in env


def test_checked_memory_epoch_uses_op_epoch_not_meta_epoch(tmp_path):
    """DR replay where meta_epoch (15) > op_epoch (4) stamps op_epoch (4), never meta_epoch (15)."""

    binding2 = _binding(tmp_path / "op_epoch_only")
    core2 = MemoryCore(CoreConfig(binding2))
    core2.initialize()
    ctx2 = _ctx(binding2)
    try:
        ev = core2.record_event(
            ctx2, source_event(source_event_key="k-dr", content="dr target payload"), scope_id="TEST-scope"
        )
        p2 = capture_inbox._prepared_ingress(
            source_event(source_event_key="staged-dr", content="unrelated dr payload"), ctx2
        )
        tok2, body2 = capture_inbox._envelope(core2.storage, ctx2, p2, "TEST-scope", None)
        body2["entry_state_version"] = 0
        assert staging.keep(
            binding2.data_directory, core2.storage.path, "TEST-scope", tok2, body2, staged_memory_epoch=2
        )
        req_dr = {
            "protocol_version": "1.1",
            "target_refs": [ev.event_refs[0].ref],
            "mode": "delete",
            "expected_revisions": {ev.event_refs[0].ref: 1},
            "request_id": "req-dr-replay",
        }
        with core2.storage.write(ctx2) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET memory_epoch=3 WHERE singleton=1")
            t_dr = DeleteTarget("event", ev.event_refs[0].ref, 1, "TEST-scope", ctx2.project_id, ctx2.branch_id)
            op_dr = tx.deletions.block(req_dr, (t_dr,), now=core2.clock.utc_now())
        # Reset staged file back to epoch 2 and advance meta_epoch to 15 before replaying apply_blocks(op_dr).
        paths2 = staging.pending_paths(binding2.data_directory, ("TEST-scope",), ctx2.project_id, ctx2.branch_id)
        assert len(paths2) == 1
        staging.unlink_locked(binding2.data_directory, paths2[0])
        assert staging.keep(
            binding2.data_directory, core2.storage.path, "TEST-scope", tok2, body2, staged_memory_epoch=2
        )
        with core2.storage.write(ctx2) as tx:
            tx._check(write=True).execute("UPDATE instance_meta SET memory_epoch=15 WHERE singleton=1")
            t_dr = DeleteTarget("event", ev.event_refs[0].ref, 1, "TEST-scope", ctx2.project_id, ctx2.branch_id)
            tx.deletions.apply_blocks(op_dr, (t_dr,), delete=True, now=core2.clock.utc_now())
        paths2 = staging.pending_paths(binding2.data_directory, ("TEST-scope",), ctx2.project_id, ctx2.branch_id)
        assert len(paths2) == 1
        env2 = json.loads(staging.read(paths2[0]).decode("utf-8"))
        assert env2["checked_memory_epoch"] == 4
    finally:
        core2.recall_diagnostics.close()


def test_bilateral_capped_lexical_detects_overlap_truncation_even_within_cap(tmp_path):
    """Bilateral DESC/ASC half-slices overlapping on high-hit rows must widen when COUNT(matched) < COUNT(grouped)."""

    with _open_core(tmp_path / "bilateral_trunc") as (core, ctx, binding):
        # 2 two-term echo rows (hits=2) + 1 one-term real row (hits=1) => grouped has 3 rows <= cap(4).
        # With cap=4 (newest=2, oldest=2) ordered by hits DESC: BOTH half-slices pick the same 2 hits=2 rows,
        # dropping the hits=1 real row unless _truncated checks COUNT(matched) < COUNT(grouped)!
        echo_ctx = replace(ctx, actor_origin="memory_reinjection")
        for i in range(2):
            ev = source_event(
                source_event_key=f"echo-{i}",
                content="bilateral_alpha bilateral_beta echo text",
                role="tool",
                origin="memory_reinjection",
            )
            core.record_event(echo_ctx, ev, scope_id="TEST-scope")
        real = core.record_event(
            ctx,
            source_event(source_event_key="real-1", content="bilateral_alpha genuine message"),
            scope_id="TEST-scope",
        )
        with core.storage.read(ctx) as tx:
            conn = tx._check()
            term_ids = [
                row[0]
                for row in conn.execute(
                    "SELECT term_id FROM lexical_terms WHERE term IN ('bilateral_alpha', 'bilateral_beta')"
                ).fetchall()
            ]
            assert len(term_ids) == 2
            exec_calls = {"n": 0}

            class _CountingConn:
                def execute(self, sql, params=()):
                    exec_calls["n"] += 1
                    return conn.execute(sql, params)

            spec = retrieval_storage._LexicalCapSpec(
                limit=1,
                corpus_size=50,
                initial_cap=4,
                unbounded_tail=True,
                bilateral=True,
                multi_spelling=False,
            )
            rows = retrieval_storage._execute_capped_lexical(
                _CountingConn(),
                query_parts=(
                    "p.term_id",
                    "",
                    "SELECT source_id,term_id FROM lexical_postings WHERE term_id IN (?,?)",
                    "?",
                    "",
                    "",
                    "",
                    "",
                    "m.hits DESC, m.source_id DESC",
                    "hits DESC, ",
                ),
                base_params=(tuple(term_ids), ("TEST-scope", ctx.project_id, ctx.branch_id)),
                spec=spec,
                remaining=lambda: 5.0,
            )
            assert exec_calls["n"] >= 2
            assert any(row["event_id"] == real.event_refs[0].ref for row in rows)


def test_kept_recaller_close_sync_and_timeout_no_leak(monkeypatch):
    """KeptRecaller.close() closes synchronously once recall finishes, and never leaks if close() times out."""
    import threading

    @dataclass
    class _Diag:
        capability_gaps: tuple[str, ...] = ()
        recall_vectors: bool = False

    # Case 1: close() waits for active recall and closes handler synchronously before returning.
    entered, release = threading.Event(), threading.Event()
    closed_count = {"n": 0}

    class _SyncHandler:
        runtime_ready = True
        diagnostics = _Diag()

        def resident_recall_for(self, *_a, **_k):
            entered.set()
            assert release.wait(5.0)
            return {"ok": True}

        def close(self):
            closed_count["n"] += 1

    rec1 = local_endpoint.KeptRecaller(_SyncHandler)
    t1 = threading.Thread(target=rec1, args=({"prompt": "hi"}, (), (), 5.0))
    t1.start()
    assert entered.wait(5.0)
    close_done = threading.Event()

    def _run_close():
        rec1.close()
        close_done.set()

    tc = threading.Thread(target=_run_close)
    tc.start()
    time.sleep(0.05)
    assert not close_done.is_set()
    release.set()
    t1.join(5.0)
    tc.join(5.0)
    assert close_done.is_set()
    assert closed_count["n"] == 1
    assert rec1._handler is None

    # Case 2: close() times out while recall is still running; recall's finally must close handler (zero leak).
    monkeypatch.setattr(local_endpoint, "CLOSE_WAIT_SECONDS", 0.05)
    entered2, release2, closed_ev = threading.Event(), threading.Event(), threading.Event()
    closed_count2 = {"n": 0}

    class _TimeoutHandler:
        runtime_ready = True
        diagnostics = _Diag()

        def resident_recall_for(self, *_a, **_k):
            entered2.set()
            assert release2.wait(5.0)
            return {"ok": True}

        def close(self):
            closed_count2["n"] += 1
            closed_ev.set()

    rec2 = local_endpoint.KeptRecaller(_TimeoutHandler)
    t2 = threading.Thread(target=rec2, args=({"prompt": "hi"}, (), (), 5.0))
    t2.start()
    assert entered2.wait(5.0)
    rec2.close()  # Returns after CLOSE_WAIT_SECONDS timeout.
    assert closed_count2["n"] == 0
    release2.set()
    t2.join(5.0)
    assert closed_ev.wait(5.0)
    assert closed_count2["n"] == 1
    assert rec2._handler is None


def test_kept_recaller_stamp_rebuild_failure_closes_old_and_warm_start_failure_resets(monkeypatch):
    """Failed rebuild after stamp change closes the displaced handler; failed warm thread start sets _warming."""
    import threading

    @dataclass
    class _Diag:
        capability_gaps: tuple[str, ...] = ()
        recall_vectors: bool = False

    closed_old = threading.Event()

    class _FirstHandler:
        runtime_ready = True
        diagnostics = _Diag()

        def resident_recall_for(self, *_a, **_k):
            return {"ok": True}

        def close(self):
            closed_old.set()

    stamp = ["v1"]
    builds = {"n": 0}

    def _build():
        builds["n"] += 1
        if builds["n"] == 1:
            return _FirstHandler()
        raise RuntimeError("broken config after stamp change")

    rec = local_endpoint.KeptRecaller(_build, stamp=lambda: stamp[0])
    assert rec({"prompt": "a"}, (), (), 5.0) is not None
    stamp[0] = "v2"
    with pytest.raises(RuntimeError, match="broken config"):
        rec({"prompt": "b"}, (), (), 5.0)
    assert closed_old.wait(5.0)
    assert rec._handler is None

    # Failed warm thread start must set _warming and restore _keeping so close() never skips cleanup.
    def _boom(_self):
        raise RuntimeError("cannot start thread")

    monkeypatch.setattr(local_endpoint.threading.Thread, "start", _boom)
    rec_warm = local_endpoint.KeptRecaller(_FirstHandler)
    with pytest.raises(RuntimeError, match="cannot start thread"):
        rec_warm.warm()
    assert rec_warm._warming is not None and rec_warm._warming.is_set()
    assert rec_warm._keeping is False


def test_live_episode_hydration_rejects_uncited_suppressed_lineage_member(tmp_path):
    """An episode with a resume must not hydrate in live modes when an uncited lineage member is row-suppressed."""

    from scope_recall.core.episodes import source_watermark
    from scope_recall.core.retrieval import CandidateRef, SearchContext, SearchLimits

    binding = _binding(tmp_path / "ep_lineage")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = replace(_ctx(binding), task_anchor="deploy-task")
    other_ctx = replace(_ctx(binding), session_id="TEST-other-session")
    try:
        s1 = core.record_event(ctx, source_event(source_event_key="ep-s1", content="step one"), scope_id="TEST-scope")
        s2 = core.record_event(
            other_ctx, source_event(source_event_key="ep-s2", content="step two"), scope_id="TEST-scope"
        )
        cited = f"{s1.event_refs[0].ref}@{s1.event_refs[0].revision}"
        accepted = core.records.accept_consolidation(
            ctx,
            {
                "protocol_version": "1.1",
                "source_refs": [cited],
                "claim_proposals": [],
                "resume_proposals": [
                    {
                        "episode_ref": None,
                        "goal": {"text": "step one", "evidence_refs": [cited]},
                        "decisions": [],
                        "verified_progress": [],
                        "open_items": [],
                        "blockers": [],
                        "next_step": None,
                        "next_step_basis": "unknown",
                        "artifact_refs": [],
                        "source_watermark": source_watermark([cited]),
                        "evidence_refs": [cited],
                    }
                ],
                "reference_proposals": [],
            },
            scope_id="TEST-scope",
            remaining_seconds=10,
        )
        from scope_recall.core import lineage

        ep = accepted.items[0]
        with core.storage.write(ctx) as tx:
            lineage.link(
                tx._check(write=True),
                "episode",
                ep.ref,
                ep.revision,
                s2.event_refs[0].ref,
                s2.event_refs[0].revision,
            )
        cand = CandidateRef("episode", ep.ref, ep.revision, "exact_ref")
        search = SearchContext(
            "step one", "current", None, (), SearchLimits(), core.clock.monotonic() + 5.0, "2026-06-02T00:00:00Z", ctx
        )
        reader = RetrievalStorage(clock=core.clock)
        with core.storage.read(ctx) as tx:
            assert reader.hydrate(tx, cand, search) is not None
        # Row-suppress only the uncited lineage member s2 without marking episodes.suppressed=1.
        with core.storage.write(ctx) as tx:
            tx._check(write=True).execute(
                "UPDATE source_events SET suppressed=1 WHERE event_id=?", (s2.event_refs[0].ref,)
            )
        with core.storage.read(ctx) as tx:
            assert reader.hydrate(tx, cand, search) is None
    finally:
        core.recall_diagnostics.close()
