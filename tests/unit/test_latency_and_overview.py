"""Regression and contract tests for latency hardening and macro overview retrieval."""

from __future__ import annotations

import contextvars
import itertools
import shutil
import threading
import time
from dataclasses import replace
from datetime import UTC, date, timedelta

import pytest
from scope_recall.adapters.clients import local_endpoint
from scope_recall.adapters.hermes.tool_surface import tool_schemas
from scope_recall.contracts import ContractError, validate_model_request
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.claims import Qualification
from scope_recall.core.injection_guard import blocked_refs
from scope_recall.core.management import MemoryManagement
from scope_recall.core.overview_storage import OverviewOptions, collect_overview
from scope_recall.core.recall_policy import claim_embedding_text
from scope_recall.core.recall_scope import asks_broad_recap, query_time
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.retrieval import SearchContext
from scope_recall.core.retrieval_storage import (
    _posting_source,
    _run_lexical_with_fallback,
)
from scope_recall.core.worker import WorkerConfig, drain_worker
from scope_recall.core.worker_projection import _live_claim

from tests.contract.test_claims import accept, capture, draft
from tests.v11_support import context, recall_request


class _FixedClock:
    def __init__(self, moment: str = "2026-12-29T12:00:00Z") -> None:
        self._moment = moment

    def utc_now(self) -> str:
        return self._moment

    def monotonic(self) -> float:
        return time.monotonic()


def _make_app(tmp_path, *, now: str = "2026-12-29T12:00:00Z"):
    ctx = replace(context(tmp_path / "TEST-latency-overview"), project_id="TEST-project", branch_id="TEST-main")
    clock = _FixedClock(now)
    core = MemoryCore(CoreConfig(ctx.binding), clock=clock)
    core.initialize()
    core.test_sequence = itertools.count(1)
    return core, ctx, clock


def _window(first: str, last: str) -> tuple[str, str]:
    end = date.fromisoformat(last) + timedelta(days=1)
    return f"{first}T00:00:00.000000Z", f"{end.isoformat()}T00:00:00.000000Z"


def test_read_session_reuses_connection_isolates_threads_and_releases_on_write_and_exit(tmp_path):
    core, ctx, _clock = _make_app(tmp_path)
    conns: list[int] = []
    worker_errors: list[BaseException] = []
    worker_conns: list[int] = []
    with core.storage.read_session():
        with core.storage.read(ctx) as tx1:
            conns.append(id(tx1._check()))
            before = tx1._check().execute("SELECT COUNT(*) FROM source_events").fetchone()[0]
        with core.storage.read(ctx) as tx2:
            conns.append(id(tx2._check()))
        # copy_context() into another thread must NEVER reuse the parent thread's SQLite connection.
        copied = contextvars.copy_context()

        def worker():
            try:
                with core.storage.read(ctx) as wtx:
                    worker_conns.append(id(wtx._check()))
                    wtx._check().execute("SELECT 1").fetchone()
            except BaseException as exc:  # noqa: BLE001
                worker_errors.append(exc)

        t = threading.Thread(target=lambda: copied.run(worker))
        t.start()
        t.join(timeout=5.0)
        assert not worker_errors, worker_errors
        assert worker_conns and worker_conns[0] != conns[0]

        # Interleaved same-thread write safely drops the idle pooled read handle and next read sees the write.
        capture(core, ctx, "TEST-read-session fresh write between reads.")
        with core.storage.read(ctx) as tx3:
            after = tx3._check().execute("SELECT COUNT(*) FROM source_events").fetchone()[0]
    assert len(conns) == 2 and conns[0] == conns[1]
    assert after == before + 1
    core.recall_diagnostics.close()
    # Deterministic close on read_session exit must allow directory removal on Windows.
    shutil.rmtree(ctx.binding.data_directory)
    assert not ctx.binding.data_directory.exists()


def test_claim_lexical_dirty_does_not_leak_on_suppress_delete_purge_and_worker_sweeps(tmp_path):
    core, ctx, _clock = _make_app(tmp_path)
    src1 = capture(core, ctx, "TEST-project 缓存引擎使用 Redis。")
    c1 = accept(core, ctx, draft(src1, "Redis", kind="fact", predicate="缓存引擎")).items[0]
    src2 = capture(core, ctx, "TEST-project 队列引擎使用 RabbitMQ。")
    c2 = accept(core, ctx, draft(src2, "RabbitMQ", kind="fact", predicate="队列引擎")).items[0]

    # Suppress must NOT trigger claim_lexical_dirty (read_blocked untouched).
    capture(core, ctx, f"不要主动提 {c1.ref}。TEST-project 缓存引擎使用 Redis。", when="2026-12-29T12:01:00Z")
    core.forget(
        ctx,
        {"protocol_version": "1.1", "target_refs": [c1.ref], "mode": "suppress", "expected_revisions": {c1.ref: 1}},
        remaining_seconds=10,
    )
    with core.storage.read(ctx) as tx:
        dirty_after_suppress = tx._check().execute("SELECT COUNT(*) FROM claim_lexical_dirty").fetchone()[0]
    assert dirty_after_suppress == 0

    # Delete + purge_sqlite must leave zero dirty rows.
    capture(core, ctx, f"删除 {c2.ref}。TEST-project 队列引擎使用 RabbitMQ。", when="2026-12-29T12:02:00Z")
    receipt = core.forget(
        ctx,
        {"protocol_version": "1.1", "target_refs": [c2.ref], "mode": "delete", "expected_revisions": {c2.ref: 1}},
        remaining_seconds=10,
    )
    with core.storage.write(ctx) as tx:
        tx.deletions.purge_sqlite(receipt["operation_id"])
    with core.storage.read(ctx) as tx:
        dirty_after_purge = tx._check().execute("SELECT COUNT(*) FROM claim_lexical_dirty").fetchone()[0]
    assert dirty_after_purge == 0

    # Simulate legacy leaked dirty row and verify worker upkeep reconciles it to 0.
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("INSERT OR IGNORE INTO claim_lexical_dirty VALUES (?)", (c1.ref,))
    drain_worker(core.storage, core.clock, ctx, config=WorkerConfig(owner_id="TEST-worker"), remaining_seconds=5.0)
    with core.storage.read(ctx) as tx:
        dirty_after_worker = tx._check().execute("SELECT COUNT(*) FROM claim_lexical_dirty").fetchone()[0]
    assert dirty_after_worker == 0
    core.recall_diagnostics.close()


def test_bilateral_posting_windows_and_bounded_fallback():
    seen_windows: list[dict[str, int]] = []

    def fake_run(windows: dict[str, int]):
        seen_windows.append(dict(windows))
        return []

    rows, final_windows = _run_lexical_with_fallback(fake_run, {"alpha": 100}, lambda: 1.0)
    assert rows == []
    # Must never issue an unbounded empty-dict fallback.
    assert seen_windows == [{"alpha": 100}, {"alpha": 400}, {"alpha": 1600}]
    assert final_windows == {"alpha": 1600}

    sql, params = _posting_source(("alpha", "beta"), {"alpha": 100}, bilateral=True)
    assert "ORDER BY source_id DESC LIMIT ?" in sql
    assert "ORDER BY source_id ASC LIMIT ?" in sql
    assert params.count("alpha") == 4
    assert 50 in params


def test_local_endpoint_stuck_isolates_routes_until_all_slots_saturated():
    ep = object.__new__(local_endpoint.HookEndpoint)
    ep.lock = local_endpoint.threading.Lock()
    now = time.monotonic()
    route_a = ("/home/a", "hermes")
    route_b = ("/home/b", "codex")
    ep.inflight = {1: (route_a, now - 2.0)}

    # Single-tenant endpoint fails globally on any overdue slot; multi-tenant shared resident waits for all slots.
    ep.resident = True
    ep.binding = object()
    assert ep._stuck(route_a) is True
    assert ep._stuck(route_b) is False
    assert ep._stuck() is True
    assert ep._all_slots_stuck() is False
    assert ep._globally_stuck() is False
    assert ep.stuck_for() >= 1.5

    # Only when all MAX_CONCURRENT slots are overdue does a multi-tenant server globally fail /hello and /rerank.
    ep.inflight = {i: (route_a, now - 2.0) for i in range(local_endpoint.MAX_CONCURRENT)}
    assert ep._stuck(route_b) is True
    assert ep._all_slots_stuck() is True
    assert ep._globally_stuck() is True


def test_recall_request_accepts_overview_and_validates_since_until(tmp_path):
    core, ctx, _clock = _make_app(tmp_path)
    req = validate_model_request(
        "recall_request",
        {
            "protocol_version": "1.1",
            "request_id": "TEST-ov-1",
            "query": "回顾这一年的项目进展",
            "mode": "overview",
            "since": "2026-06-01T08:00:00+08:00",
            "until": "2026-12-29T08:00:00+08:00",
            "max_items": 12,
            "budget_tokens": 4096,
        },
        ctx,
    )
    assert req["mode"] == "overview"
    assert req["since"] == "2026-06-01T00:00:00Z"
    assert req["until"] == "2026-12-29T00:00:00Z"

    with pytest.raises(ContractError) as exc:
        validate_model_request(
            "recall_request",
            {
                "protocol_version": "1.1",
                "request_id": "TEST-ov-bad",
                "query": "invalid range",
                "mode": "overview",
                "since": "2026-12-01T00:00:00Z",
                "until": "2026-06-01T00:00:00Z",
                "max_items": 10,
                "budget_tokens": 4096,
            },
            ctx,
        )
    assert exc.value.code == "INPUT_INVALID"

    # Hermes tool schema exposes overview + since + until with descriptions.
    recall_schema = next(item for item in tool_schemas() if item["name"] == "recall")
    props = recall_schema["parameters"]["properties"]
    assert "overview" in props["mode"]["enum"]
    assert "since" in props and "description" in props["since"]
    assert "until" in props and "description" in props["until"]
    core.recall_diagnostics.close()


def test_overview_stratifies_across_months_skips_vector_and_honors_private_and_bounds(tmp_path):
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    # Seed claims across 4 distinct months, with heavy December volume that would drown June-Oct in recency-only sort.
    months = [
        ("2026-06-15T10:00:00Z", "TEST-june-milestone", "完成机器人结构原型"),
        ("2026-08-18T10:00:00Z", "TEST-aug-milestone", "切换到异步调度架构"),
        ("2026-10-20T10:00:00Z", "TEST-oct-milestone", "上线跨设备共享记忆"),
    ]
    for when, subj, val in months:
        clock._moment = when
        src = capture(core, ctx, f"{subj} 进展 {val}。", when=when)
        accept(core, ctx, draft(src, val, kind="decision", predicate="进展", subject=subj))
    for idx in range(15):
        when = f"2026-12-{10 + idx:02d}T10:00:00Z"
        clock._moment = when
        src = capture(core, ctx, f"TEST-dec-{idx} 进展 十二月迭代第{idx}版。", when=when)
        accept(core, ctx, draft(src, f"十二月迭代第{idx}版", kind="fact", predicate="进展", subject=f"TEST-dec-{idx}"))
    clock._moment = "2026-12-29T12:00:00Z"

    # Verify vector port is NEVER called by mode="overview".
    vector_calls = 0

    class SpyVectorPort:
        available = True

        def search(self, *_args, **_kwargs):
            nonlocal vector_calls
            vector_calls += 1
            return ()

    core.recall_pipeline.vector_port = SpyVectorPort()

    pkt = core.recall_packet(
        ctx,
        recall_request(
            query="回顾这一年的项目进展",
            mode="overview",
            max_items=6,
            budget_tokens=4096,
            request_id="TEST-ov-strat",
        ),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    assert vector_calls == 0
    assert pkt["status"] == "ok"
    assert not any(gap.startswith("budget_item_cap") for gap in pkt["gaps"]), pkt["gaps"]
    returned_months = {item.get("occurred_at", "")[:7] for item in pkt["items"]}
    assert {"2026-06", "2026-08", "2026-10", "2026-12"} <= returned_months, returned_months

    # Explicit since/until restricts overview strictly to June..September.
    bounded = core.recall_packet(
        ctx,
        {
            **recall_request(
                query="夏季阶段回顾",
                mode="overview",
                max_items=10,
                budget_tokens=4096,
                request_id="TEST-ov-bounded",
            ),
            "since": "2026-06-01T00:00:00Z",
            "until": "2026-09-30T23:59:59Z",
        },
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    bounded_months = {item.get("occurred_at", "")[:7] for item in bounded["items"]}
    assert bounded_months == {"2026-06", "2026-08"}

    # Broad multi-month explicit history query must soft-land onto multi-month milestones rather than Dec-only.
    history_pkt = core.recall_packet(
        ctx,
        recall_request(
            query="回顾这一年的主要里程碑",
            mode="history",
            max_items=8,
            budget_tokens=4096,
            request_id="TEST-hist-softland",
        ),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    history_months = {item.get("occurred_at", "")[:7] for item in history_pkt["items"]}
    assert len(history_months) >= 3, history_months

    # Full private mode must block overview completely.
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.private_on(target="global")
    private_pkt = core.recall_packet(
        ctx,
        recall_request(query="回顾这一年", mode="overview", max_items=6, budget_tokens=4096, request_id="TEST-ov-priv"),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    assert private_pkt["items"] == []
    assert "private_mode:full" in private_pkt["gaps"]
    core.recall_diagnostics.close()


def test_profile_ranks_pinned_and_high_importance_ahead_of_claim_id_and_alphabet(tmp_path):
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    # Create low-importance alphabetically-early claims and one high-importance + one pinned alphabetically-late claim.
    low_refs = []
    for idx in range(8):
        when = f"2026-10-{10 + idx:02d}T10:00:00Z"
        clock._moment = when
        src = capture(core, ctx, f"TEST-project aaa_low_{idx} 普通信息{idx}。", when=when)
        saved = accept(core, ctx, draft(src, f"普通信息{idx}", kind="fact", predicate=f"aaa_low_{idx}")).items[0]
        low_refs.append(saved.ref)
    clock._moment = "2026-12-20T10:00:00Z"
    src_hi = capture(core, ctx, "TEST-project zzz_critical 核心架构原则。", when="2026-12-20T10:00:00Z")
    hi = accept(core, ctx, draft(src_hi, "核心架构原则", kind="fact", predicate="zzz_critical")).items[0]
    clock._moment = "2026-12-21T10:00:00Z"
    src_pin = capture(core, ctx, "TEST-project zzz_pinned 置顶红线规则。", when="2026-12-21T10:00:00Z")
    pinned = accept(core, ctx, draft(src_pin, "置顶红线规则", kind="fact", predicate="zzz_pinned")).items[0]
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        for ref in low_refs:
            conn.execute("UPDATE claims SET importance=1, pinned=0 WHERE claim_id=?", (ref,))
        conn.execute("UPDATE claims SET importance=5, pinned=0 WHERE claim_id=?", (hi.ref,))
        conn.execute("UPDATE claims SET importance=4, pinned=1 WHERE claim_id=?", (pinned.ref,))
    clock._moment = "2026-12-29T12:00:00Z"

    prof = core.profile(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": "TEST-prof-sal",
            "subject": "TEST-project",
            "max_items": 2,
            "budget_tokens": 4096,
        },
    )
    facts = prof["sections"]["facts"]
    assert [item["ref"] for item in facts] == [pinned.ref, hi.ref]
    core.recall_diagnostics.close()


def test_derived_summary_and_observation_embedding_text_and_enqueue(tmp_path):
    assert (
        claim_embedding_text(
            {
                "kind": "fact",
                "subject": "summary:deadbeef:0",
                "predicate": "summary",
                "value_text": "用户决定迁移到新内核",
            }
        )
        == "用户决定迁移到新内核"
    )
    core, ctx, _clock = _make_app(tmp_path)
    src = capture(core, ctx, "TEST-project 观察记录：每周五下午复盘。")
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            {
                "kind": "fact",
                "subject": "summary:abcdef01:0",
                "predicate": "summary",
                "value_text": "讨论了每周五下午复盘的安排",
                "conditions": [],
                "statement_kind": "assertion",
                "valid_from": None,
                "valid_to": None,
                "evidence_spans": [{"source_ref": src.ref, "source_revision": src.revision, "quote": "每周五下午复盘"}],
            },
            Qualification("active", "derived_summary", "grounded_session_summary"),
            recorded_at="2026-12-29T12:00:00Z",
        )
        enqueued = (
            tx._check()
            .execute(
                "SELECT work_type, state FROM work_items WHERE subject_ref=? AND subject_revision=?",
                (saved.ref, saved.revision),
            )
            .fetchall()
        )
        flags = tx._check().execute("SELECT entity_indexed FROM claims WHERE claim_id=?", (saved.ref,)).fetchone()
    assert ("embed", "pending") in [(r[0], r[1]) for r in enqueued]
    assert flags[0] == 1
    core.recall_diagnostics.close()


@pytest.mark.parametrize(
    ("query", "first", "last"),
    (
        ("2026年的所有决策", "2026-01-01", "2026-09-30"),
        ("今年的项目回顾", "2026-01-01", "2026-09-30"),
        ("回顾这一年的经历", "2025-09-30", "2026-09-30"),
        ("去年做了什么", "2025-01-01", "2025-12-31"),
        ("最近6个月的主要变化", "2026-03-30", "2026-09-30"),
        ("过去半年的工作总结", "2026-03-30", "2026-09-30"),
        ("What shipped in 2026?", "2026-01-01", "2026-09-30"),
        ("Summary of the past year", "2025-09-30", "2026-09-30"),
        ("Highlights from last 3 months", "2026-06-30", "2026-09-30"),
    ),
)
def test_multi_month_and_year_calendar_spans_parse_structurally(query, first, last):
    # Broad multi-month/yearly horizons MUST NOT leak into default narrow query_time (auto/current).
    assert query_time(query, now="2026-09-30T09:30:00Z", zone=UTC) is None, query
    parsed = query_time(query, now="2026-09-30T09:30:00Z", zone=UTC, include_broad=True)
    assert parsed is not None and parsed.windows == (_window(first, last),), query


def test_overview_buckets_delayed_consolidated_claims_by_real_occurred_at(tmp_path):
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    # Capture a June event, but consolidate/accept its claim months later in December (recorded_from = Dec!).
    src_june = capture(core, ctx, "TEST-delayed-june 进展 完成六月核心原型。", when="2026-06-15T10:00:00Z")
    clock._moment = "2026-12-28T10:00:00Z"
    delayed_claim = accept(
        core, ctx, draft(src_june, "完成六月核心原型", kind="decision", predicate="进展", subject="TEST-delayed-june")
    ).items[0]
    src_dec = capture(core, ctx, "TEST-dec-live 进展 十二月线上发布。", when="2026-12-28T11:00:00Z")
    dec_claim = accept(
        core, ctx, draft(src_dec, "十二月线上发布", kind="decision", predicate="进展", subject="TEST-dec-live")
    ).items[0]
    clock._moment = "2026-12-29T12:00:00Z"

    # Querying June..August MUST recover the delayed-consolidated June claim via its real evidence occurred_at.
    summer = core.recall_packet(
        ctx,
        {
            **recall_request(
                query="夏季回顾", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-ov-delay-sum"
            ),
            "since": "2026-06-01T00:00:00Z",
            "until": "2026-08-31T23:59:59Z",
        },
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    assert delayed_claim.ref in {item["ref"] for item in summer["items"]}

    # Querying December MUST return December's claim and NEVER let the June claim pollute December.
    dec = core.recall_packet(
        ctx,
        {
            **recall_request(
                query="十二月回顾", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-ov-delay-dec"
            ),
            "since": "2026-12-01T00:00:00Z",
            "until": "2026-12-31T23:59:59Z",
        },
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    dec_refs = {item["ref"] for item in dec["items"]}
    assert dec_claim.ref in dec_refs
    assert delayed_claim.ref not in dec_refs
    core.recall_diagnostics.close()


def test_overview_fair_share_prevents_oversized_summaries_from_starving_months(tmp_path):
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    # Seed 6 months each with one oversized claim (~1,500 tokens) and one compact high-signal decision (~50 tokens).
    for month in (6, 7, 8, 9, 10, 11):
        when = f"2026-{month:02d}-15T10:00:00Z"
        clock._moment = when
        big_text = f"第{month}月完整详述 " + ("架构复盘与详细流水记录 " * 150)
        s_big = capture(core, ctx, f"TEST-big-{month} 详述 {big_text}", when=when)
        c_big = accept(
            core, ctx, draft(s_big, big_text, kind="decision", predicate="详述", subject=f"TEST-big-{month}")
        ).items[0]
        s_compact = capture(core, ctx, f"TEST-m{month} 里程碑 完成第{month}月关键交付。", when=when)
        c_compact = accept(
            core,
            ctx,
            draft(s_compact, f"完成第{month}月关键交付", kind="decision", predicate="里程碑", subject=f"TEST-m{month}"),
        ).items[0]
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute("UPDATE claims SET importance=5, pinned=1 WHERE claim_id=?", (c_big.ref,))
            conn.execute("UPDATE claims SET importance=4, pinned=0 WHERE claim_id=?", (c_compact.ref,))
    clock._moment = "2026-12-29T12:00:00Z"

    pkt = core.recall_packet(
        ctx,
        recall_request(
            query="回顾这一年", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-ov-fair"
        ),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    months = {str(item.get("occurred_at") or "")[:7] for item in pkt["items"]}
    assert {"2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"} <= months, months
    core.recall_diagnostics.close()


@pytest.mark.parametrize(
    "query",
    (
        "Does this prompt fit in 2000 tokens?",
        "Completed in 2024 ms",
        "Big Brother in 1984",
        "附近3个月租房价格",
        "临近半年总结怎么写",
        "这一年级有多少人",
    ),
)
def test_query_time_rejects_numeric_units_and_chinese_compound_false_positives(query):
    assert query_time(query, now="2026-12-29T12:00:00Z", zone=UTC, include_broad=True) is None, query


def test_query_time_parses_relative_year_month_and_day_as_single_window():
    day_parsed = query_time("去年9月18日聊了什么？", now="2026-12-29T12:00:00Z", zone=UTC)
    assert day_parsed is not None and day_parsed.windows == (_window("2025-09-18", "2025-09-18"),)
    month_parsed = query_time("去年9月聊了什么？", now="2026-12-29T12:00:00Z", zone=UTC)
    assert month_parsed is not None and month_parsed.windows == (_window("2025-09-01", "2025-09-30"),)
    this_month_parsed = query_time("今年3月份发生了什么？", now="2026-12-29T12:00:00Z", zone=UTC)
    assert this_month_parsed is not None and this_month_parsed.windows == (_window("2026-03-01", "2026-03-31"),)


def test_asks_broad_recap_is_linear_time_and_accurate():
    assert asks_broad_recap("回顾 的主要里程碑") is True
    assert asks_broad_recap("这一年都做了哪些主要工作？"[3:]) is True
    assert asks_broad_recap("的所有决策") is True
    assert asks_broad_recap("Summary of the") is True
    assert asks_broad_recap("whatdidwedosummary") is False
    assert asks_broad_recap("我有没有提过量子计算？") is False
    started = time.perf_counter()
    assert asks_broad_recap("的" * 60 + "X") is False
    assert asks_broad_recap("总结" * 30 + "X") is False
    assert time.perf_counter() - started < 0.05


def test_injection_guard_blocked_refs_preserves_scope_and_session_isolation(tmp_path):
    core, ctx, _clock = _make_app(tmp_path)
    ctx_other = replace(ctx, session_id="TEST-session-other")
    src_held = capture(core, ctx, "TEST-held content with shared group key.", when="2026-12-29T10:00:00Z")
    src_clean = capture(core, ctx_other, "TEST-clean content in other session.", when="2026-12-29T10:01:00Z")
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        group_key = conn.execute(
            "SELECT source_group_key FROM source_events WHERE event_id=?", (src_held.ref,)
        ).fetchone()[0]
        conn.execute(
            "UPDATE source_events SET source_group_key=?, segment_index=1, segment_total=2 WHERE event_id=?",
            (group_key, src_clean.ref),
        )
        conn.execute(
            "INSERT INTO source_safety(source_ref,source_revision,state,rules_json,scanned_at,reviewed_at) "
            "VALUES (?,?, 'quarantined', '[\"prompt_injection\"]', ?, NULL)",
            (src_held.ref, src_held.revision, "2026-12-29T10:00:01Z"),
        )
    with core.storage.read(ctx) as tx:
        blocked = blocked_refs(tx, "event", (src_held.ref, src_clean.ref))
    assert src_held.ref in blocked
    assert src_clean.ref not in blocked
    core.recall_diagnostics.close()


def test_overview_excludes_suppressed_honors_future_empty_window_and_blocks_unrelated_topic_leak(tmp_path):
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    clock._moment = "2026-06-15T10:00:00Z"
    s1 = capture(core, ctx, "TEST-visible 进展 完成六月核心开发。", when="2026-06-15T10:00:00Z")
    c_vis = accept(
        core, ctx, draft(s1, "完成六月核心开发", kind="decision", predicate="进展", subject="TEST-visible")
    ).items[0]
    clock._moment = "2026-08-15T10:00:00Z"
    s2 = capture(core, ctx, "TEST-suppressed 进展 被压制的八月记录。", when="2026-08-15T10:00:00Z")
    c_sup = accept(
        core, ctx, draft(s2, "被压制的八月记录", kind="decision", predicate="进展", subject="TEST-suppressed")
    ).items[0]
    clock._moment = "2026-12-29T12:00:00Z"
    capture(core, ctx, f"不要主动提 {c_sup.ref}。TEST-suppressed 进展 被压制的八月记录。", when="2026-12-29T11:00:00Z")
    core.forget(
        ctx,
        {
            "protocol_version": "1.1",
            "target_refs": [c_sup.ref],
            "mode": "suppress",
            "expected_revisions": {c_sup.ref: 1},
        },
        remaining_seconds=10,
    )

    # Overview must exclude suppressed claims.
    ov = core.recall_packet(
        ctx,
        recall_request(query="回顾这一年", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-ov-sup"),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    refs = {item["ref"] for item in ov["items"]}
    assert c_vis.ref in refs
    assert c_sup.ref not in refs

    # Future since > now must return honest no_match, NEVER silently falling back to trailing 365 days.
    future = core.recall_packet(
        ctx,
        {
            **recall_request(
                query="未来规划", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-ov-fut"
            ),
            "since": "2027-01-01T00:00:00Z",
        },
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    assert future["items"] == []
    assert future["status"] == "no_match"

    # Seed decoy milestones containing high-frequency CN/EN framing words ("没有", "提过", "我们", "讨论", "We").
    clock._moment = "2026-09-15T10:00:00Z"
    s3 = capture(
        core,
        ctx,
        "TEST-decoy-cn 进展 评估后认为没有必要提前迁移前端，我们讨论了并提过一次。",
        when="2026-09-15T10:00:00Z",
    )
    c_decoy_cn = accept(
        core,
        ctx,
        draft(
            s3,
            "评估后认为没有必要提前迁移前端，我们讨论了并提过一次",
            kind="decision",
            predicate="进展",
            subject="TEST-decoy-cn",
        ),
    ).items[0]
    clock._moment = "2025-08-15T10:00:00Z"
    s3_old = capture(core, ctx, "TEST-decoy-2025 进展 我们讨论了数据库迁移方案。", when="2025-08-15T10:00:00Z")
    c_decoy_2025 = accept(
        core,
        ctx,
        draft(s3_old, "我们讨论了数据库迁移方案", kind="decision", predicate="进展", subject="TEST-decoy-2025"),
    ).items[0]
    clock._moment = "2026-10-15T10:00:00Z"
    s4 = capture(core, ctx, "TEST-decoy-en decision We moved billing to Stripe.", when="2026-10-15T10:00:00Z")
    accept(
        core,
        ctx,
        draft(s4, "We moved billing to Stripe", kind="decision", predicate="decision", subject="TEST-decoy-en"),
    )
    clock._moment = "2026-12-29T12:00:00Z"

    # Broad history/current queries naming unmatched hard identifiers OR Chinese/English specific topics
    # must return honest no_match even when decoys share framing words ("没有"/"提过"/"我们"/"讨论"/"we").
    for req_id, mode, query in (
        ("TEST-hist-id", "history", "2026年部署的 svc-payments-v2 用什么端口？"),
        ("TEST-hist-k8s-cn", "history", "过去半年我有没有提过 Kubernetes？"),
        ("TEST-hist-k8s-en", "history", "what did we decide about Kubernetes last year?"),
        ("TEST-hist-quantum", "history", "过去半年我有没有提过量子计算？"),
        ("TEST-curr-coffee", "current", "去年关于咖啡机有什么记录？"),
    ):
        miss = core.recall_packet(
            ctx,
            recall_request(query=query, mode=mode, max_items=8, budget_tokens=4096, request_id=req_id),
            deadline_seconds=5.0,
            background_without_evidence=False,
        )
        assert miss["items"] == [], (query, miss["items"])

    # Even when framing words overlap ("我们讨论了"), strict overview affinity must NOT admit decoy claims.
    sc_overlap = SearchContext.from_request(
        recall_request(
            query="去年关于咖啡机我们讨论了什么？",
            mode="current",
            max_items=8,
            budget_tokens=4096,
            request_id="TEST-curr-coffee-overlap",
        ),
        ctx,
        now=clock.utc_now(),
        deadline=clock.monotonic() + 5.0,
    )
    with core.storage.read(ctx) as tx:
        strict_pairs, _ = collect_overview(
            tx,
            sc_overlap,
            core.recall_pipeline.storage_reader,
            clock=clock,
            gaps=[],
            options=OverviewOptions(limit=8, require_affinity=True),
        )
    strict_refs = {cand.ref for cand, _ in strict_pairs}
    assert c_decoy_2025.ref not in strict_refs
    assert c_decoy_cn.ref not in strict_refs
    assert strict_pairs == []
    core.recall_diagnostics.close()


def test_profile_multi_alias_global_salience_and_recall_log_recording(tmp_path):
    core, base_ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    ctx = replace(
        base_ctx,
        subject_resolver=lambda subj: (
            ("TEST-owner-a", "TEST-owner-b") if subj in {None, "TEST-owner-a", "TEST-owner-b"} else ()
        ),
    )
    low_refs = []
    for idx in range(6):
        when = f"2026-12-{2 + idx:02d}T10:00:00Z"
        clock._moment = when
        src = capture(core, ctx, f"TEST-owner-a prop_{idx} 普通条目{idx}。", when=when)
        low_refs.append(
            accept(
                core,
                ctx,
                draft(src, f"普通条目{idx}", kind="fact", predicate=f"prop_{idx}", subject="TEST-owner-a"),
            )
            .items[0]
            .ref
        )
    clock._moment = "2026-12-20T10:00:00Z"
    src_pin = capture(core, ctx, "TEST-owner-b critical 别名置顶事实。", when="2026-12-20T10:00:00Z")
    pin_ref = (
        accept(core, ctx, draft(src_pin, "别名置顶事实", kind="fact", predicate="critical", subject="TEST-owner-b"))
        .items[0]
        .ref
    )
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        for ref in low_refs:
            conn.execute("UPDATE claims SET importance=1, pinned=0 WHERE claim_id=?", (ref,))
        conn.execute("UPDATE claims SET importance=5, pinned=1 WHERE claim_id=?", (pin_ref,))
    clock._moment = "2026-12-29T12:00:00Z"

    prof = core.profile(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": "TEST-prof-alias",
            "subject": "TEST-owner-a",
            "max_items": 1,
            "budget_tokens": 4096,
        },
    )
    assert [item["ref"] for item in prof["sections"]["facts"]] == [pin_ref]

    # Verify MemoryCore.recall() still records recall_diagnostics log (@logged_recall intact).
    core.recall(
        ctx,
        recall_request(query="TEST-owner-b", mode="current", max_items=4, budget_tokens=2048, request_id="TEST-log-1"),
        deadline_seconds=5.0,
    )
    assert core.recall_diagnostics.flush()
    logged = core.recall_diagnostics.store.list(limit=5)
    assert any(item.get("request_id") == "TEST-log-1" for item in logged), logged
    core.recall_diagnostics.close()


def test_retracted_summary_claim_obsoletes_embed_job_and_blocks_live_claim(tmp_path):
    core, ctx, _clock = _make_app(tmp_path)
    src = capture(core, ctx, "TEST-project 摘要测试。")
    payload = {
        "kind": "fact",
        "subject": "summary:99887766:0",
        "predicate": "summary",
        "value_text": "临时会话摘要内容",
        "conditions": [],
        "statement_kind": "assertion",
        "valid_from": None,
        "valid_to": None,
        "evidence_spans": [{"source_ref": src.ref, "source_revision": src.revision, "quote": "摘要测试"}],
    }
    with core.storage.write(ctx) as tx:
        saved = tx.claims.append(
            "TEST-scope",
            payload,
            Qualification("active", "derived_summary", "grounded_session_summary"),
            recorded_at="2026-12-29T12:00:00Z",
        )
        tx.claims.append(
            "TEST-scope",
            payload,
            Qualification("retracted", "derived_summary", "retracted_by_test"),
            recorded_at="2026-12-29T12:01:00Z",
            previous=saved,
            expected_revision=saved.revision,
        )
        rev1_state = (
            tx._check()
            .execute(
                "SELECT state FROM work_items WHERE work_type='embed' AND subject_ref=? AND subject_revision=?",
                (saved.ref, saved.revision),
            )
            .fetchone()
        )
        live_rev1 = _live_claim(tx, saved.ref, saved.revision)
    assert rev1_state is not None and rev1_state[0] == "obsolete"
    assert live_rev1 is None
    core.recall_diagnostics.close()


def test_cjk_cross_word_seam_stripping_preserves_unmatched_topics_and_unblocks_real_recaps():
    from scope_recall.core.overview_storage import (
        _AffinitySpec,
        _match_affinity,
        _strip_cjk_cross_word_seams,
        overview_item_budget_tokens,
    )
    from scope_recall.core.retrieval import RetrievedObject

    query = "我们推进的主要项目和架构决策"
    terms = frozenset(
        {"我们", "们推", "推进", "进的", "的主", "主要", "要项", "项目", "目和", "和架", "架构", "构决", "决策"}
    )
    df = {
        "我们": 64,
        "们推": 0,
        "推进": 64,
        "进的": 2,
        "的主": 2,
        "主要": 64,
        "要项": 0,
        "项目": 64,
        "目和": 1,
        "和架": 0,
        "架构": 64,
        "构决": 0,
        "决策": 64,
    }
    cleaned = _strip_cjk_cross_word_seams(query, terms, df)
    assert cleaned == frozenset({"我们", "推进", "主要", "项目", "架构", "决策"})
    common_spec = _AffinitySpec(cleaned, frozenset(), (), True, all_common=True)
    assert _match_affinity("完成存储层架构重构决策", common_spec) == 2

    # Absent rare topic terms ("火星基地") must NEVER be stripped even next to high-DF terms ("项目和架构").
    rare_query = "火星基地的项目和架构决策"
    rare_terms = frozenset({"火星", "星基", "基地", "地的", "的项", "项目", "目和", "和架", "架构", "构决", "决策"})
    rare_df = {
        "火星": 0,
        "星基": 0,
        "基地": 0,
        "地的": 5,
        "的项": 2,
        "项目": 64,
        "目和": 1,
        "和架": 0,
        "架构": 64,
        "构决": 0,
        "决策": 64,
    }
    rare_cleaned = _strip_cjk_cross_word_seams(rare_query, rare_terms, rare_df)
    assert {"火星", "星基", "基地"} <= rare_cleaned

    # Evidence-ref-heavy summaries must reflect envelope token overhead so fair-share defers them.
    compact = RetrievedObject(
        kind="claim",
        ref="claim-a",
        revision=1,
        content="关键决策",
        origin="human_direct",
        basis="direct_report",
        temporal_status="current",
        evidence_refs=("event-" + "a" * 64 + "@1",),
        applicability="",
        expandable=False,
        metadata=(),
    )
    ref_heavy = RetrievedObject(
        kind="claim",
        ref="claim-b",
        revision=1,
        content="关键决策",
        origin="human_direct",
        basis="derived_summary",
        temporal_status="current",
        evidence_refs=tuple(f"event-{i:064x}@1" for i in range(16)),
        applicability="",
        expandable=False,
        metadata=(),
    )
    assert overview_item_budget_tokens(ref_heavy) - overview_item_budget_tokens(compact) >= 400


def test_privacy_blocks_episode_with_private_full_member_and_suppressed_claim(tmp_path):
    """overview and non-gatekeeper current must block private_mode:full episodes and suppressed claims."""
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    ctx_task = replace(ctx, task_anchor="TEST-shared-mixed-task")
    clock._moment = "2026-06-10T10:00:00Z"
    s_pub = capture(
        core, ctx_task, "TEST-pub 进展 公开六月混合阶段任务记录 应被压制的公开来源断言。", when="2026-06-10T10:00:00Z"
    )
    ctx_priv = replace(ctx_task, session_id="TEST-session-private")
    clock._moment = "2026-06-11T10:00:00Z"
    capture(core, ctx_priv, "TEST-priv 机密混合阶段内容不应泄露。", when="2026-06-11T10:00:00Z")
    with core.storage.read(ctx) as tx:
        ep_row = tx._check().execute("SELECT episode_id FROM episodes LIMIT 1").fetchone()
        assert ep_row is not None
        mixed_ep_id = ep_row[0]
    # Put TEST-session-private under an active private_mode:full interval.
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.private_on(target="session", session="TEST-session-private", mode="full")
    # Also create a claim backed by the public source and suppress it directly.
    clock._moment = "2026-06-12T10:00:00Z"
    c_sup = accept(
        core, ctx, draft(s_pub, "应被压制的公开来源断言", kind="decision", predicate="进展", subject="TEST-pub")
    ).items[0]
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute("UPDATE claims SET suppressed=1 WHERE claim_id=?", (c_sup.ref,))
    clock._moment = "2026-12-29T12:00:00Z"

    # 1. mode="overview" must withhold both the mixed private episode and the suppressed claim.
    ov = core.recall_packet(
        ctx,
        recall_request(
            query="回顾六月阶段", mode="overview", max_items=10, budget_tokens=4096, request_id="TEST-privacy-ov"
        ),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    ov_refs = {item["ref"] for item in ov["items"]}
    assert mixed_ep_id not in ov_refs
    assert c_sup.ref not in ov_refs

    # 2. mode="current" (for_gatekeeper=False / off) must also withhold both via visible_query_pairs + _recheck.
    cur = core.recall_packet(
        ctx,
        recall_request(
            query="混合阶段 应被压制的公开来源断言",
            mode="current",
            max_items=10,
            budget_tokens=4096,
            request_id="TEST-privacy-cur",
        ),
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    cur_refs = {item["ref"] for item in cur["items"]}
    assert mixed_ep_id not in cur_refs
    assert c_sup.ref not in cur_refs
    core.recall_diagnostics.close()


def test_multi_spelling_lexical_cap_and_complex_claim_distinct_limit(tmp_path):
    """Multi-spelling lexical queries stay capped while keeping every spelling; complex claims cap & DISTINCT."""
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    # Seed 24 docs matching snake_case spelling and 3 older docs matching kebab-case spelling.
    for idx in range(24):
        capture(
            core,
            ctx,
            f"TEST-ms-a-{idx} cache_engine_v2 payload {idx}.",
            when=f"2026-12-{1 + (idx % 20):02d}T10:00:00Z",
        )
    rare_refs = {
        capture(
            core,
            ctx,
            f"TEST-ms-b-{idx} cache-engine-v2 payload {idx}.",
            when="2026-12-01T09:00:00Z",
        ).ref
        for idx in range(3)
    }

    sc_ms = SearchContext.from_request(
        recall_request(
            query="cache_engine_v2 cache-engine-v2 payload",
            mode="current",
            max_items=6,
            budget_tokens=4096,
            request_id="TEST-ms-cap",
        ),
        ctx,
        now=clock.utc_now(),
        deadline=clock.monotonic() + 5.0,
    )
    with core.storage.read(ctx) as tx:
        lex_cands = core.recall_pipeline.storage_reader.lexical(tx, sc_ms, limit=6)
    assert len(lex_cands) <= 6
    assert {c.ref for c in lex_cands} & rare_refs

    # Complex claim search with many claims: respects limit and uses DISTINCT term_id counts.
    for idx in range(15):
        s = capture(
            core, ctx, f"TEST-cc-{idx} 服务部署采用 docker_compose 与 nginx_proxy。", when="2026-12-20T10:00:00Z"
        )
        accept(
            core,
            ctx,
            draft(s, "docker_compose 与 nginx_proxy", kind="fact", predicate="部署", subject=f"TEST-cc-{idx}"),
        )
    sc = SearchContext.from_request(
        recall_request(
            query="docker_compose nginx_proxy 部署方案",
            mode="current",
            max_items=2,
            budget_tokens=4096,
            request_id="TEST-cc-cap",
        ),
        ctx,
        now=clock.utc_now(),
        deadline=clock.monotonic() + 5.0,
    )
    with core.storage.read(ctx) as tx:
        cands = core.recall_pipeline.storage_reader.claims(tx, sc, limit=2)
    assert len(cands) <= 2
    core.recall_diagnostics.close()


def test_overview_edge_seams_alias_or_tz_buckets_window_months_and_month_ranges():
    """Overview affinity and fallback: edge seams, leading '的', alias OR, UTC+8 buckets, windowed months."""
    from datetime import datetime, timezone

    from scope_recall.core.overview_storage import (
        _AffinitySpec,
        _calendar_buckets,
        _clean_affinity_text,
        _match_affinity,
        _strip_cjk_cross_word_seams,
        covered_months,
    )
    from scope_recall.core.retrieval import CandidateRef, RetrievedObject

    # Leading '的' strip after year removal ("2026年的主要项目和架构" -> rest "的主要项目和架构" -> "主要项目和架构").
    assert _clean_affinity_text("的主要项目和架构") == "主要项目和架构"
    # Boundary CJK seam before/after Latin token ("今年Redis的缓存架构" / "数据库迁移的进展").
    terms = frozenset({"的缓", "缓存", "存架", "架构", "据库", "库迁", "迁移", "移的", "的进", "进展"})
    df = {
        "的缓": 1,
        "缓存": 64,
        "存架": 0,
        "架构": 64,
        "据库": 64,
        "库迁": 0,
        "迁移": 64,
        "移的": 1,
        "的进": 1,
        "进展": 64,
    }
    assert "的缓" not in _strip_cjk_cross_word_seams("Redis的缓存架构", terms, df)
    assert "移的" not in _strip_cjk_cross_word_seams("数据库迁移的进展", terms, df)
    assert "的进" not in _strip_cjk_cross_word_seams("数据库迁移的进展", terms, df)

    # Disjunctive alias matching: matching EITHER alias in one entity group satisfies entity_fence.
    alias_spec = _AffinitySpec(
        frozenset({"架构"}), frozenset(), (frozenset({"atlas", "阿特拉斯"}),), True, all_common=False
    )
    assert _match_affinity("阿特拉斯系统完成存储层架构升级", alias_spec) is not None
    assert _match_affinity("atlas 完成架构升级", alias_spec) is not None
    assert _match_affinity("unrelated 完成架构升级", alias_spec) is None

    # Local UTC+8 calendar buckets: 2026-01-01..2026-12-31 in +08:00 stays 12 buckets (Jan..Dec), not 13 with 2025-12!
    tz8 = timezone(timedelta(hours=8))
    start_dt = datetime(2026, 1, 1, 0, 0, tzinfo=tz8).astimezone(UTC)
    end_dt = datetime(2027, 1, 1, 0, 0, tzinfo=tz8).astimezone(UTC)
    buckets = _calendar_buckets(start_dt, end_dt, zone=tz8)
    assert len(buckets) == 12
    assert buckets[0][0] == "2026-01" and buckets[-1][0] == "2026-12"

    # covered_months with window ignores out-of-window items.
    def _pair(stamp: str) -> tuple[CandidateRef, RetrievedObject]:
        return (
            CandidateRef("claim", f"c-{stamp}", 1, "lexical", 1, 1.0),
            RetrievedObject(
                ref=f"c-{stamp}",
                revision=1,
                kind="claim",
                content="x",
                origin="human_direct",
                temporal_status="current",
                applicability="",
                evidence_refs=(),
                basis="direct_report",
                expandable=False,
                metadata=(("occurred_at", stamp),),
            ),
        )

    pairs = [_pair("2025-11-10T10:00:00Z"), _pair("2026-06-10T10:00:00Z")]
    assert covered_months(pairs, window=(datetime(2026, 1, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC))) == {
        "2026-06"
    }

    # Month ranges inherit left-hand year; "in 2026-05" is NOT misparsed as whole year 2026.
    r1 = query_time("去年9月到12月做了什么", now="2026-12-29T12:00:00Z", zone=UTC, include_broad=True)
    assert r1 is not None and r1.windows == (_window("2025-09-01", "2025-12-31"),)
    r2 = query_time("2025年3月到6月的主要变化", now="2026-12-29T12:00:00Z", zone=UTC, include_broad=True)
    assert r2 is not None and r2.windows == (_window("2025-03-01", "2025-06-30"),)
    iso_month = query_time("What shipped in 2026-05?", now="2026-12-29T12:00:00Z", zone=UTC, include_broad=True)
    assert iso_month is None or iso_month.windows != (_window("2026-01-01", "2026-12-29"),)


def test_profile_keeps_effective_claim_behind_future_retraction_and_preserve_overview_spread(tmp_path):
    """Profile keeps active rev behind newer proposed head; _preserve_overview_spread keeps missing months."""
    from scope_recall.core.retrieval import CandidateRef, RetrievedObject

    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    clock._moment = "2026-06-10T10:00:00Z"
    src = capture(core, ctx, "TEST-project 架构语言使用 Rust。", when="2026-06-10T10:00:00Z")
    c1 = accept(core, ctx, draft(src, "Rust", kind="fact", predicate="架构语言", subject="TEST-project")).items[0]
    # Append a newer 'proposed' head revision (not active) — effective active rev 1 must still appear in profile!
    with core.storage.write(ctx) as tx:
        ver1 = tx.claims.version(c1.ref, c1.revision)
        tx.claims.append(
            "TEST-scope",
            ver1.payload,
            Qualification("proposed", "direct_report", "pending_review"),
            recorded_at="2026-06-15T10:00:00Z",
            previous=ver1,
            expected_revision=ver1.revision,
        )
    clock._moment = "2026-12-29T12:00:00Z"
    prof = core.profile(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": "TEST-prof-hist-head",
            "subject": "TEST-project",
            "max_items": 4,
            "budget_tokens": 4096,
        },
    )
    assert c1.ref in {item["ref"] for item in prof["sections"]["facts"]}

    # _preserve_overview_spread protects missing-month overview milestones pushed past max_items by reranking.
    def _mk(ref: str, src_name: str, stamp: str) -> tuple[CandidateRef, RetrievedObject]:
        return (
            CandidateRef("claim", ref, 1, src_name, 1, 0.5),
            RetrievedObject(
                ref=ref,
                revision=1,
                kind="claim",
                content=ref,
                origin="human_direct",
                temporal_status="current",
                applicability="",
                evidence_refs=(),
                basis="direct_report",
                expandable=False,
                metadata=(("occurred_at", stamp),),
            ),
        )

    reordered = [
        *(_mk(f"dec-{i}", "lexical", f"2026-12-{10 + i:02d}T10:00:00Z") for i in range(6)),
        _mk("ov-jun", "overview", "2026-06-15T10:00:00Z"),
        _mk("ov-aug", "overview", "2026-08-15T10:00:00Z"),
        _mk("ov-oct", "overview", "2026-10-15T10:00:00Z"),
    ]
    sc = SearchContext.from_request(
        recall_request(
            query="2026年主要里程碑", mode="history", max_items=6, budget_tokens=4096, request_id="TEST-spread"
        ),
        ctx,
        now=clock.utc_now(),
        deadline=clock.monotonic() + 5.0,
    )
    spread = core.recall_pipeline._preserve_overview_spread(reordered, sc)
    top6_refs = [c.ref for c, _ in spread[:6]]
    assert top6_refs[:2] == ["dec-0", "dec-1"]
    assert {"ov-jun", "ov-aug", "ov-oct"} <= set(top6_refs), top6_refs
    core.recall_diagnostics.close()


def test_as_of_z_vs_offset_sql_and_event_hydration_bounds(tmp_path):
    """UTC SQL bounds: +00:00 rows at the exact same second as a Z as_of bound must be included consistently."""
    core, ctx, clock = _make_app(tmp_path, now="2026-12-29T12:00:00Z")
    src = capture(core, ctx, "TEST-tz-token 边界测试。", when="2026-12-10T10:00:00Z")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).execute(
            "UPDATE source_events SET occurred_at='2026-12-10T10:00:00.000000+00:00' WHERE event_id=?",
            (src.ref,),
        )
    pkt = core.recall_packet(
        ctx,
        {
            **recall_request(
                query="TEST-tz-token", mode="as_of", max_items=4, budget_tokens=4096, request_id="TEST-tz-asof"
            ),
            "as_of": "2026-12-10T10:00:00Z",
        },
        deadline_seconds=5.0,
        background_without_evidence=False,
    )
    assert src.ref in {item["ref"] for item in pkt["items"]}
    core.recall_diagnostics.close()
