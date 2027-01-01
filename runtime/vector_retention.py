"""Expire only tool-output embeddings beyond the configured retention window.

Source text, lexical postings, claims and evidence remain in the truth store.
Raw deletions are fenced against import replay and binary codes are removed
by the worker's next index page.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..core.deadline import RequestDeadline, using_request_deadline
from ..core.events import WITHHELD_TOOL_OUTPUT_SQL
from ..vector.compaction import parse_time
from .validation import utc_now

#: Seconds of the drain budget set aside for one pass; below it the pass waits.
RESERVE_SECONDS = 8.0
#: Per-pass wall-clock ceiling so one retention sweep never dominates a worker pass.
PASS_BUDGET_SECONDS = 15.0
#: Sources one pass may expire.  A backlog is cleared over consecutive drains,
#: each deleting one batch, so no single pass holds the store for long.
BATCH_LIMIT = 2000
#: Source IDs inspected per bounded Phase-2 page so large stores never perform full-table scans.
SCAN_PAGE_SOURCES = 10_000
#: Wall-clock slice for incremental Phase-2 catch-up inside one scheduled drain pass.
CATCHUP_SCAN_SECONDS = 5.0
#: With no backlog a pass runs this often.  Incremental cursor passes inspect only
#: new source IDs since the previous pass, with a daily incremental full cycle.
PASS_INTERVAL = timedelta(hours=1)
FULL_RESCAN_INTERVAL = timedelta(hours=24)
FAILED_RETRY_INTERVAL = timedelta(minutes=5)
STATE_FILENAME = "retention-state.json"
STATE_SCHEMA = "scope-recall.vector-retention.v1"


def _scopes_digest(scopes: list[str], embedding_space: str) -> str:
    return hashlib.sha256(json.dumps([embedding_space, scopes], separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _resume_cursor(prior: dict[str, Any], days: int, scopes_hash: str, moment: datetime) -> tuple[int, str]:
    """Return ``(phase2_after_id, cycle_started_at)`` when prior incremental state is still valid."""
    cycle_raw = prior.get("phase2_cycle_started_at")
    cycle_at = parse_time(cycle_raw) if isinstance(cycle_raw, str) else None
    cursor = prior.get("phase2_cursor")
    if (
        prior.get("retention_days") == days
        and prior.get("scopes_hash") == scopes_hash
        and type(cursor) is int
        and cursor > 0
        and cycle_at is not None
        and moment - cycle_at < FULL_RESCAN_INTERVAL
    ):
        return cursor, str(cycle_raw)
    return 0, _stamp(moment)


def expire_if_due(
    store: Any, config: Any, storage: Any, context: Any, *, available_seconds: float, now: datetime | None = None
) -> dict[str, Any] | None:
    """Expire one batch when a window is set and a pass is due.  Returns the receipt, or ``None``.

    Never raises.  A pass that cannot run leaves the store and the ledger as
    they were, and the next drain tries again; failing the drain would trade a
    tidiness problem for an availability one.
    """
    vector = getattr(config, "vector", None)
    days = getattr(vector, "tool_output_retention_days", 0) if vector is not None else 0
    delete = getattr(store, "delete_by_ids", None)
    if store is None or not days or not callable(delete) or available_seconds < RESERVE_SECONDS:
        return None
    moment = now or datetime.now(UTC)
    storage_dir = Path(vector.storage_dir)
    prior_state = read_state(storage_dir)
    if not pass_due(prior_state, days, now=moment):
        return None
    cutoff = (moment - timedelta(days=days)).isoformat()
    embedding_space = config.embedding_space_id()
    scopes_hash = _scopes_digest(sorted(context.allowed_scope_ids), embedding_space)
    phase2_after_id, cycle_started_at = _resume_cursor(prior_state, days, scopes_hash, moment)
    scan_state: dict[str, Any] = {
        "after_id": phase2_after_id,
        "prior_database_id": prior_state.get("database_id"),
        "max_scan_seconds": CATCHUP_SCAN_SECONDS,
    }
    started = time.monotonic()
    receipt: dict[str, Any] = {"started_at": _stamp(moment), "retention_days": days, "cutoff": cutoff}
    try:
        by_reason = expire_tool_vectors(
            storage,
            context,
            delete,
            embedding_space=embedding_space,
            cutoff=cutoff,
            limit=BATCH_LIMIT,
            remaining_seconds=min(available_seconds, PASS_BUDGET_SECONDS),
            scan_state=scan_state,
        )
    except Exception as exc:  # noqa: BLE001 - see docstring; upkeep never fails a drain.
        receipt.update(
            outcome="failed",
            error=type(exc).__name__,
            expired=0,
            backlog=bool(prior_state.get("backlog")),
        )
        if phase2_after_id > 0:
            for key in ("phase2_cursor", "phase2_cycle_started_at", "scopes_hash", "database_id"):
                if key in prior_state:
                    receipt[key] = prior_state[key]
    else:
        expired = sum(by_reason.values())
        receipt.update(
            outcome="expired" if expired else "nothing_due",
            expired=expired,
            by_reason=dict(sorted(by_reason.items())),
            backlog=expired >= BATCH_LIMIT or bool(scan_state.get("has_more")),
            phase2_cursor=scan_state.get("cursor_source_id", 0),
            phase2_cycle_started_at=cycle_started_at if scan_state.get("cursor_valid", True) else _stamp(moment),
            scopes_hash=scopes_hash,
            database_id=scan_state.get("database_id"),
        )
    elapsed = time.monotonic() - started
    receipt.update(finished_at=_stamp(moment + timedelta(seconds=elapsed)), seconds=round(elapsed, 3))
    write_state(storage_dir, receipt)
    return receipt


def next_due_at(state: dict[str, Any], days: int, *, now: datetime) -> datetime:
    """Next retention pass time: immediately on backlog or changed window, 5 min after failure, else hourly."""
    if state.get("retention_days") != days:
        return now
    last = parse_time(state.get("finished_at"))
    if last is None:
        return now
    if state.get("outcome") == "failed":
        return max(now, last + FAILED_RETRY_INTERVAL)
    if state.get("backlog"):
        return now
    return max(now, last + PASS_INTERVAL)


def pass_due(state: dict[str, Any], days: int, *, now: datetime) -> bool:
    """A pass is due at once after a backlog or a changed window, after short backoff on failure, else hourly."""
    return next_due_at(state, days, now=now) <= now


#: A tool output the capture filter withheld, in this release's form and the
#: 2.0 release's (see ``core/events.py``).  Cheap enough to test first.
#: Both conditions are read against ``source_events e``; ``maintenance/shared_import.py``
#: uses them too, so an import never queues an embedding this pass would expire at once.
OMITTED_TOOL_OUTPUT = WITHHELD_TOOL_OUTPUT_SQL
_OMITTED_KEEPER = WITHHELD_TOOL_OUTPUT_SQL.replace("e.", "f.")
#: An earlier, still readable and non-expired tool output in the same scope with the same content.
REPEATED_TOOL_OUTPUT = """EXISTS (SELECT 1 FROM source_events f WHERE f.scope_id=e.scope_id AND f.role='tool'
    AND f.content_sha256=e.content_sha256 AND f.read_blocked=0
    AND COALESCE(json_extract(f.extra_json,'$._scope_recall_admission.disposition'),'')!='source_only'
    AND NOT EXISTS (
        SELECT 1 FROM expired_vectors x WHERE x.source_ref=f.event_id AND x.source_revision=f.source_revision
    )
    AND (f.persisted_at<e.persisted_at OR (f.persisted_at=e.persisted_at AND f.event_id<e.event_id)))"""


_PHASE2_KEEPER_SQL = f"""SELECT 1 FROM source_events f INDEXED BY source_content
    WHERE f.scope_id=? AND f.role='tool' AND f.content_sha256=?
      AND f.persisted_at>=?
      AND f.read_blocked=0 AND f.suppressed=0
      AND NOT EXISTS (
          SELECT 1 FROM object_blocks b
          WHERE b.object_kind='event' AND b.object_ref=f.event_id
            AND (b.read_blocked=1 OR b.suppressed=1)
      )
      AND NOT (
          instr(COALESCE(f.extra_json,''), 'source_only') > 0
          AND COALESCE(json_extract(f.extra_json,'$._scope_recall_admission.disposition'),'')='source_only'
      )
      AND NOT EXISTS (
          SELECT 1 FROM expired_vectors x
          WHERE x.source_ref=f.event_id AND x.source_revision=f.source_revision
      )
      AND EXISTS (
          SELECT 1 FROM work_items w
          WHERE w.work_type='embed' AND w.subject_ref=f.event_id
            AND w.subject_revision=f.source_revision AND w.state='done'
      )
      AND NOT ({_OMITTED_KEEPER})
      AND (f.persisted_at<? OR (f.persisted_at=? AND f.event_id<?))
    LIMIT 1"""


def _clamp_tail_cursor(
    conn: sqlite3.Connection, scopes: list[str], *, cutoff: str, advanced: int, scan_state: dict[str, Any]
) -> None:
    """When caught up to tail, clamp behind any in-flight tool embed within the last page."""
    marks = ",".join("?" for _ in scopes)
    pending_row = conn.execute(
        f"SELECT MIN(e.rowid) FROM work_items w "
        f"JOIN source_events e ON e.event_id=w.subject_ref AND e.source_revision=w.subject_revision "
        f"WHERE w.work_type='embed' AND w.state IN ('pending','leased') "
        f"AND e.rowid>? AND e.rowid<=? AND e.role='tool' AND e.persisted_at>=? AND (+e.scope_id) IN ({marks})",
        (max(0, advanced - SCAN_PAGE_SOURCES), advanced, cutoff, *scopes),
    ).fetchone()
    if pending_row is not None and pending_row[0] is not None:
        scan_state["cursor_source_id"] = max(int(pending_row[0]) - 1, 0)


def _scan_phase2_incremental(
    conn: sqlite3.Connection,
    scopes: list[str],
    rows: list[tuple[Any, ...]],
    *,
    cutoff: str,
    limit: int,
    db_id: str | None,
    scan_deadline: float,
    scan_state: dict[str, Any] | None,
) -> None:
    """Walk bounded ``rowid`` pages using clustered PK + ``source_content`` index, appending into ``rows``."""
    marks = ",".join("?" for _ in scopes)
    phase2_after_id = int(scan_state.get("after_id") or 0) if scan_state is not None else 0
    max_rid = int(conn.execute("SELECT coalesce(max(rowid), 0) FROM source_events").fetchone()[0] or 0)
    cursor_valid = (
        phase2_after_id > 0
        and phase2_after_id <= max_rid
        and (scan_state is None or scan_state.get("prior_database_id") == db_id)
    )
    cursor = phase2_after_id if cursor_valid else 0
    advanced = cursor
    if scan_state is not None:
        scan_state.update(
            database_id=db_id,
            cursor_valid=cursor_valid,
            cursor_source_id=cursor,
            has_more=cursor < max_rid,
            made_progress=False,
        )
    if len(rows) < limit and cursor < max_rid:
        page_sql = f"""SELECT e.rowid,e.event_id,e.source_revision,e.scope_id,e.content_sha256,e.persisted_at,
               ({OMITTED_TOOL_OUTPUT}) AS is_omitted
            FROM source_events e
            WHERE e.rowid>? AND e.rowid<=?
              AND e.role='tool' AND e.persisted_at>=? AND (+e.scope_id) IN ({marks})
              AND NOT EXISTS (
                  SELECT 1 FROM expired_vectors x
                  WHERE x.source_ref=e.event_id AND x.source_revision=e.source_revision
              )
              AND EXISTS (
                  SELECT 1 FROM work_items w
                  WHERE w.work_type='embed' AND w.subject_ref=e.event_id
                    AND w.subject_revision=e.source_revision AND w.state='done'
              )
            ORDER BY e.persisted_at,e.event_id"""
        while advanced < max_rid and len(rows) < limit:
            if advanced > cursor and time.monotonic() >= scan_deadline:
                break
            upper = min(max_rid, advanced + SCAN_PAGE_SOURCES)
            page = conn.execute(page_sql, (advanced, upper, cutoff, *scopes)).fetchall()
            page_found: list[tuple[Any, ...]] = []
            page_complete = True
            for _rid, eid, rev, scope_id, sha, persisted_at, is_omitted in page:
                if is_omitted:
                    page_found.append((eid, rev, "omitted"))
                elif (
                    conn.execute(
                        _PHASE2_KEEPER_SQL, (scope_id, sha, cutoff, persisted_at, persisted_at, eid)
                    ).fetchone()
                    is not None
                ):
                    page_found.append((eid, rev, "repeat"))
                if len(rows) + len(page_found) >= limit:
                    # Page was truncated mid-range; keep cursor at page start so skipped IDs re-enter next pass.
                    page_complete = False
                    break
            rows.extend(page_found)
            if not page_complete:
                break
            advanced = upper
            if scan_state is not None:
                scan_state.update(
                    cursor_source_id=advanced,
                    has_more=advanced < max_rid,
                    made_progress=advanced > cursor,
                )
    if scan_state is not None and advanced >= max_rid and len(rows) < limit:
        _clamp_tail_cursor(conn, scopes, cutoff=cutoff, advanced=advanced, scan_state=scan_state)


def expire_tool_vectors(
    storage: Any,
    context: Any,
    delete: Callable[[list[str]], Any],
    *,
    embedding_space: str,
    cutoff: str,
    limit: int,
    remaining_seconds: float,
    scan_state: dict[str, Any] | None = None,
) -> Counter:
    """Delete the vectors of the oldest expired tool outputs, then record them by reason.

    A tool output is expired when it entered the store (``persisted_at``)
    before the cutoff, so imported history gets the full window from the day
    of its import.  Two kinds go at once, whatever their age: a repeat of an
    earlier tool output in the same scope (the earlier copy keeps its vector),
    and a summary the capture filter left in place of an output it withheld.
    Both are what the intake gate keeps as sources only; the pass clears
    the vectors they still carry.  Only sources whose embed work finished are
    touched; one still waiting to be embedded is left for a later pass.

    The store goes first.  A pass that dies between the two steps leaves
    vectors gone and rows unwritten, and the next pass repeats an idempotent
    delete.  The other order would leave vectors the ledger says are gone, and
    nothing would ever come back for them.
    """
    scopes = sorted(context.allowed_scope_ids)
    if not scopes or limit <= 0:
        return Counter()
    marks = ",".join("?" for _ in scopes)
    now_mono = time.monotonic()
    overall_deadline = now_mono + max(0.05, remaining_seconds)
    # Keep headroom inside remaining_seconds for vector delete + expired_vectors write so retention cannot
    # overrun its budget and eat into the worker's request reserve.
    write_reserve = min(4.0, remaining_seconds * 0.25)
    read_budget = max(0.05, remaining_seconds - write_reserve)
    read_deadline = now_mono + read_budget
    scan_cap = scan_state.get("max_scan_seconds") if scan_state is not None else None
    phase2_after_id = int(scan_state.get("after_id") or 0) if scan_state is not None else 0
    scan_deadline = min(read_deadline, now_mono + float(scan_cap)) if scan_cap is not None else read_deadline
    rows: list[tuple[Any, ...]] = []
    with storage.read(context, remaining_seconds=read_budget) as tx:
        conn = tx._check()
        conn.set_progress_handler(lambda: int(time.monotonic() > read_deadline), 2_000)
        try:
            db_row = conn.execute("SELECT database_id FROM instance_meta WHERE singleton=1").fetchone()
            db_id = str(db_row[0]) if db_row is not None and db_row[0] is not None else None
            # Phase 1: rows strictly older than cutoff always expire and always sort before rows >= cutoff.
            # Using (+e.scope_id) guides SQLite onto source_persisted_at so a window backlog stops at LIMIT
            # without scanning recent history or materializing duplicate-hash groups.
            rows = list(
                conn.execute(
                    f"""SELECT e.event_id,e.source_revision,
                       CASE WHEN ({OMITTED_TOOL_OUTPUT}) THEN 'omitted' ELSE 'window' END AS reason
                    FROM source_events e
                    WHERE e.persisted_at<?
                      AND e.role='tool' AND (+e.scope_id) IN ({marks})
                      AND NOT EXISTS (
                          SELECT 1 FROM expired_vectors x
                          WHERE x.source_ref=e.event_id AND x.source_revision=e.source_revision
                      )
                      AND EXISTS (
                          SELECT 1 FROM work_items w WHERE w.work_type='embed'
                            AND w.subject_ref=e.event_id AND w.subject_revision=e.source_revision
                            AND w.state='done'
                      )
                    ORDER BY e.persisted_at,e.event_id LIMIT ?""",
                    (cutoff, *scopes, limit),
                ).fetchall()
            )
            # Phase 2: only when older-than-cutoff rows did not fill the batch, advance bounded rowid pages.
            if len(rows) < limit:
                _scan_phase2_incremental(
                    conn,
                    scopes,
                    rows,
                    cutoff=cutoff,
                    limit=limit,
                    db_id=db_id,
                    scan_deadline=scan_deadline,
                    scan_state=scan_state,
                )
            elif scan_state is not None:
                same_db = scan_state.get("prior_database_id") == db_id
                scan_state.update(
                    database_id=db_id,
                    cursor_valid=same_db and phase2_after_id > 0,
                    cursor_source_id=phase2_after_id if same_db else 0,
                    has_more=True,
                )
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT or "interrupted" in str(exc).lower():
                if not rows and not (scan_state and scan_state.get("made_progress")):
                    raise TimeoutError("vector retention deadline exceeded") from None
            else:
                raise
        finally:
            conn.set_progress_handler(None, 0)
    if not rows:
        return Counter()
    if overall_deadline - time.monotonic() <= 0:
        raise TimeoutError("vector retention deadline exceeded")
    with using_request_deadline(RequestDeadline.from_absolute(overall_deadline, now=time.monotonic())):
        delete([f"p10:{ref}@{revision}:{embedding_space}" for ref, revision, _reason in rows])
    expired_at = utc_now()
    write_budget = min(remaining_seconds, max(0.5, overall_deadline - time.monotonic()))
    with storage.write(context, remaining_seconds=write_budget) as tx:
        tx._check(write=True).executemany(
            "INSERT OR IGNORE INTO expired_vectors(source_ref,source_revision,expired_at,reason) VALUES (?,?,?,?)",
            [(ref, revision, expired_at, reason) for ref, revision, reason in rows],
        )
    return Counter(reason for _ref, _revision, reason in rows)


def read_state(storage_dir: Path) -> dict[str, Any]:
    """The last pass's receipt, or an empty mapping when there has been none."""
    try:
        raw = json.loads((Path(storage_dir) / STATE_FILENAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict) or raw.get("schema") != STATE_SCHEMA:
        return {}
    return raw


def write_state(storage_dir: Path, payload: dict[str, Any]) -> None:
    """Record a receipt.  Never raises: this is a report, not a commitment."""
    directory = Path(storage_dir)
    record = {"schema": STATE_SCHEMA, **payload}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        partial = directory / f"{STATE_FILENAME}.partial"
        partial.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(partial, directory / STATE_FILENAME)
    except OSError:
        return


def _stamp(moment: datetime) -> str:
    """The ``Z``-suffixed form every worker receipt carries (``validation.utc_now``)."""
    return moment.isoformat().replace("+00:00", "Z")


__all__ = ["BATCH_LIMIT", "PASS_INTERVAL", "RESERVE_SECONDS", "expire_if_due", "expire_tool_vectors", "pass_due"]
