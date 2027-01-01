"""Lossy, nonblocking ingress to an independent recall log writer."""

from __future__ import annotations

import atexit
import json
import sqlite3
import threading
import time
import weakref
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Full, Queue
from uuid import uuid4

from .file_lock import advisory_file_lock
from .recall_log_storage import RecallLogStore

_WRITERS: weakref.WeakSet = weakref.WeakSet()

# Readers wait at most this long; after that they see only committed records.
VIEW_WAIT_SECONDS = 2.0
_HEALTH_LOCK_TIMEOUT_S = 0.5
_TRANSIENT_RETRY_DELAYS = (0.05, 0.15, 0.35)


def _is_transient_lock_error(exc: BaseException) -> bool:
    """Whether a write error reflects brief multi-process lock/checkpoint contention worth retrying."""
    if isinstance(exc, TimeoutError):
        return True
    if isinstance(exc, sqlite3.OperationalError):
        lowered = str(exc).casefold()
        return "busy" in lowered or "locked" in lowered
    return False


class RecallLogWriter:
    """Own a bounded queue; start lazily and retire after the queue becomes idle."""

    def __init__(self, store: RecallLogStore):
        self.store = store
        self.observe: Callable[[], dict] | None = None
        self.queue: Queue = Queue(store.policy.queue_size)
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.closed = False
        self._flush_deadline: float | None = None
        self.stopping = threading.Event()
        self.dropped_full = 0
        self.write_failures = 0
        self.last_loss_at = None
        self.written = 0
        self.published = dict(dropped_full=0, write_failures=0, written=0)
        _WRITERS.add(self)

    def submit(self, record: dict) -> None:
        """Never wait for disk or queue capacity; failures are counted locally."""
        with self.lock:
            if self.closed:
                self.write_failures += 1
                self._note_loss(record)
                return
            try:
                self.queue.put_nowait(record)
            except Full:
                self.dropped_full += 1
                self._note_loss(record)
            if self.thread is None and not self.queue.empty():
                self.thread = threading.Thread(target=self._run, name="recall-log", daemon=True)
                try:
                    self.thread.start()
                except RuntimeError:
                    self.thread = None
                    raise

    def _write_once(self, record: dict) -> None:
        if "prune_at" in record:
            self.store.prune(record["prune_at"])
        else:
            if self.observe is not None:
                record["background"].update(self.observe())
            self.store.write(record)
            self.written += 1

    def _apply_record(self, record: dict) -> None:
        for attempt in range(len(_TRANSIENT_RETRY_DELAYS) + 1):
            try:
                self._write_once(record)
                return
            except Exception as exc:  # noqa: BLE001 - retry only transient contention; caller logs permanent failures.
                delay = _TRANSIENT_RETRY_DELAYS[attempt] if attempt < len(_TRANSIENT_RETRY_DELAYS) else None
                flush_deadline = self._flush_deadline
                if (
                    delay is None
                    or not _is_transient_lock_error(exc)
                    or self.stopping.is_set()
                    or self.store.cancelled.is_set()
                    or (flush_deadline is not None and time.monotonic() + delay >= flush_deadline)
                ):
                    raise
                if self.store.cancelled.wait(delay) or self.stopping.is_set():
                    raise

    def _run(self):
        while not (self.stopping.is_set() and self.queue.empty()):
            try:
                record = self.queue.get(timeout=0.1)
            except Empty:
                with self.lock:
                    if self.queue.empty():
                        self.thread = None
                        return
                continue
            try:
                self._apply_record(record)
            except Exception:  # noqa: BLE001 - a disposable log cannot fail a conversation.
                self.write_failures += 1
                self._note_loss(record)
            finally:
                try:
                    if not self.closed:
                        self._persist_health()
                finally:
                    self.queue.task_done()
        with self.lock:
            self.thread = None

    def close(self, timeout: float = 1.0) -> bool:
        """Stop ingress, drain within one deadline, then cancel and discard pending work.

        False means an active operating-system operation has not returned yet;
        SQL is interrupted and WAL recovery still protects committed records.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        reserve = min(0.2, max(0.0, timeout) / 3)
        flush_deadline = deadline - reserve
        with self.lock:
            self.closed = True
            self._flush_deadline = flush_deadline
            thread = self.thread
        dropped_on_close = False
        if not self.flush(max(0.0, flush_deadline - time.monotonic())):
            self.store.cancel()
            while True:
                try:
                    record = self.queue.get_nowait()
                except Empty:
                    break
                with self.lock:
                    self.write_failures += 1
                    self._note_loss(record)
                    dropped_on_close = True
                self.queue.task_done()
        self.stopping.set()
        if thread is not None:
            thread.join(max(0.0, deadline - time.monotonic()))
        if dropped_on_close or any(getattr(self, key) != self.published[key] for key in self.published):
            self._persist_health()
        return thread is None or not thread.is_alive()

    def health(self) -> dict:
        """Counters for this writer; persisted receipts aggregate completed deltas."""
        return dict(
            dropped_full=self.dropped_full,
            write_failures=self.write_failures,
            written=self.written,
            queued=self.queue.qsize(),
        )

    def _note_loss(self, record):
        stamp = record.get("timestamp") or record.get("prune_at") or datetime.now(UTC).isoformat()
        if self.last_loss_at is None or stamp > self.last_loss_at:
            self.last_loss_at = stamp

    def _persist_health(self):
        # Health uses a fixed sibling name, so it remains readable when the
        # database is locked. A completely full disk can prevent this too.
        path = self.store.path.with_suffix(".health.json")
        temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
        lock_timeout = (
            0.0 if (self.closed or self.stopping.is_set() or self.store.cancelled.is_set()) else _HEALTH_LOCK_TIMEOUT_S
        )
        try:
            with advisory_file_lock(path.with_suffix(".lock"), timeout_seconds=lock_timeout):
                previous = _read_health_for_update(path)
                if previous is None:
                    return
                with self.lock:
                    current = self.health()
                    last_local_loss = self.last_loss_at
                total = {key: previous.get(key, 0) + current[key] - self.published[key] for key in self.published}
                previous_loss = previous.get("last_loss_at")
                losses = [stamp for stamp in (previous_loss, last_local_loss) if stamp]
                last_loss = max(losses) if losses else None
                payload: dict[str, object] = dict(total, queued=current["queued"], last_loss_at=last_loss)
                if "loss_tracking_since" in previous:
                    payload["loss_tracking_since"] = previous["loss_tracking_since"]
                with temporary.open("x", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload, separators=(",", ":")))
                temporary.replace(path)
                with self.lock:
                    self.published = {key: current[key] for key in self.published}
        except (OSError, ValueError):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def flush(self, timeout: float | None = None) -> bool:
        """Wait only for explicit readers, tests and orderly process exit."""
        if timeout is None:
            timeout = VIEW_WAIT_SECONDS
        until = time.monotonic() + timeout
        with self.queue.all_tasks_done:
            while self.queue.unfinished_tasks:
                remaining = until - time.monotonic()
                if remaining <= 0:
                    return False
                self.queue.all_tasks_done.wait(remaining)
        return True


def _parse_health_bytes(raw: bytes) -> dict:
    value = json.loads(raw) if len(raw) <= 1024 else {}
    if not isinstance(value, dict):
        return {}
    result = {
        key: value[key]
        for key in ("dropped_full", "write_failures", "written", "queued")
        if type(value.get(key)) is int and value[key] >= 0
    }
    for key in ("last_loss_at", "loss_tracking_since"):
        if type(value.get(key)) is str:
            result[key] = value[key]
    return result


def _read_health_for_update(health_path: Path) -> dict | None:
    """Read existing health counters, distinguishing missing files from transient read/parse failures."""
    try:
        raw = health_path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    try:
        return _parse_health_bytes(raw)
    except (ValueError, TypeError):
        return None


def read_health(path: Path) -> dict:
    """Read bounded numeric status without exposing exception messages or paths."""
    try:
        return _parse_health_bytes(path.with_suffix(".health.json").read_bytes())
    except (OSError, ValueError, TypeError):
        return {}


def close_writers(directory: Path | None = None, *, timeout: float = 1.0) -> bool:
    """Retire diagnostics within one budget, optionally only inside an owned disposable directory."""
    deadline = time.monotonic() + timeout
    closed = True
    for writer in list(_WRITERS):
        if directory is None or writer.store.path.is_relative_to(directory):
            closed = writer.close(timeout=max(0.0, deadline - time.monotonic())) and closed
    return closed


atexit.register(close_writers)
