"""Disk-backed handoff when SQLite cannot acquire its inbox writer.

Only Core-prepared, fenced envelopes are written here. Entries stay outside
retrieval and become ordinary inbox rows after reauthorization.
"""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import suppress
from itertools import islice
from pathlib import Path

from .backup_primitives import atomic_write, safe_path
from .file_lock import advisory_file_lock
from .retained_artifacts import extended_path

_DIR = "capture-staging"
STAGING_DIRECTORY = _DIR
MAX_BYTES = 2 * 1024 * 1024
_MAX_ITEMS = 256
_MAX_TOTAL_BYTES = 64 * 1024 * 1024
_STALE_TMP_AGE_SECONDS = 600.0


def _prune_tmp_files(directory: Path, *, max_age_seconds: float | None = None) -> None:
    """Remove orphaned atomic-write temp files under ``staging.lock``."""
    now = time.time() if max_age_seconds is not None else None
    for item in tuple(directory.glob("*.tmp")):
        with suppress(OSError, PermissionError):
            io_item = extended_path(item)
            if max_age_seconds is not None and now is not None and (now - io_item.stat().st_mtime) < max_age_seconds:
                continue
            io_item.unlink(missing_ok=True)


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _prefix(scope_id, project_id, branch_id):
    return hashlib.sha256(_canonical([scope_id, project_id, branch_id]).encode()).hexdigest()


def keep(
    storedir: Path,
    database: Path,
    scope_id: str,
    token: str,
    body: dict,
    *,
    staged_memory_epoch: int | None = None,
) -> bool:
    """Publish the first fenced copy under a stable identity, within a per-store bound."""
    directory = extended_path(safe_path(storedir / _DIR))
    context = body["context"]
    prefix = _prefix(scope_id, context["project_id"], context["branch_id"])
    fence = body["entry_state_version"]
    path = directory / f"{prefix}-{token}-{fence}.json"
    envelope: dict[str, object] = {"scope_id": scope_id, "body": body}
    if staged_memory_epoch is not None:
        envelope["staged_memory_epoch"] = staged_memory_epoch
    payload = _canonical(envelope).encode("utf-8")
    if len(payload) > MAX_BYTES:
        return False
    directory.mkdir(mode=0o700, exist_ok=True)
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=0.05):
        _prune_tmp_files(directory, max_age_seconds=_STALE_TMP_AGE_SECONDS)
        if path.exists():
            return True
        pending = list(islice(directory.glob("*.json"), _MAX_ITEMS))
        size = 0
        for item in pending:
            try:
                size += item.stat().st_size
            except FileNotFoundError:
                # The worker transferred this item while the new prompt was being prepared.
                continue
        if len(pending) == _MAX_ITEMS or size + len(payload) > _MAX_TOTAL_BYTES:
            return False
        atomic_write(path, payload, mode=0o600, access_source=database)
        return True


def pending_paths(storedir: Path, scopes, project_id, branch_id) -> tuple[Path, ...]:
    """Return only files in the resolving worker's audience partition."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return ()
    prefixes = {_prefix(scope, project_id, branch_id) for scope in scopes}
    return tuple(sorted(item for item in directory.glob("*.json") if item.name.partition("-")[0] in prefixes))


def read(path: Path) -> bytes:
    """Read a bounded envelope from the private staging directory."""
    with extended_path(safe_path(path, must_exist=True)).open("rb") as stream:
        return stream.read(MAX_BYTES + 1)


def count_pending(storedir: Path) -> int:
    """Return the number of staged disk capture envelopes awaiting inbox replay."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob("*.json"))


def _unlink_with_retry(path: Path) -> None:
    """Unlink one staged file, tolerating transient Windows sharing locks."""
    target = extended_path(path)
    for attempt in range(3):
        try:
            target.unlink(missing_ok=True)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.015 * (attempt + 1))


def clear_all(storedir: Path, *, timeout_seconds: float = 1.0) -> int:
    """Unlink every staged envelope under ``staging.lock`` during a non-preserving restore."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    removed = 0
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=timeout_seconds):
        for path in tuple(directory.glob("*.json")):
            _unlink_with_retry(path)
            removed += 1
        _prune_tmp_files(directory)
    return removed


def read_locked(storedir: Path, path: Path, *, timeout_seconds: float = 1.0) -> bytes:
    """Read one staged envelope under ``staging.lock`` so concurrent delete purges cannot collide."""
    directory = extended_path(safe_path(storedir / _DIR))
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=timeout_seconds):
        return read(path)


def unlink_locked(storedir: Path, path: Path, *, timeout_seconds: float = 1.0) -> None:
    """Remove one promoted staged envelope under ``staging.lock``."""
    directory = extended_path(safe_path(storedir / _DIR))
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=timeout_seconds):
        _unlink_with_retry(path)


def _read_with_retry(path: Path) -> bytes | None:
    """Read a staged file, tolerating concurrent removal and transient Windows sharing errors."""
    for attempt in range(3):
        try:
            return read(path)
        except FileNotFoundError:
            return None
        except OSError:
            if attempt == 2:
                raise
            time.sleep(0.015 * (attempt + 1))
    return None


def _stamp_checked_epoch(path: Path, envelope: object, epoch_step: tuple[int, int] | None, access_source: Path) -> None:
    """Record ``checked_memory_epoch`` on a surviving staged envelope that cleared contiguous delete passes."""
    if epoch_step is None or not isinstance(envelope, dict) or type(envelope.get("staged_memory_epoch")) is not int:
        return
    min_prior_epoch, checked_epoch = epoch_step
    prior_checked = envelope.get("checked_memory_epoch", envelope["staged_memory_epoch"])
    if type(prior_checked) is not int or prior_checked < min_prior_epoch or checked_epoch <= prior_checked:
        return
    updated = {**envelope, "checked_memory_epoch": checked_epoch}
    encoded = _canonical(updated).encode("utf-8")
    if len(encoded) <= MAX_BYTES:
        atomic_write(path, encoded, mode=0o600, access_source=access_source)


def _eval_staged_envelope(raw: bytes, predicate) -> tuple[dict | None, bool]:
    """Decode one staged envelope and decide whether it must be unlinked."""
    try:
        envelope = json.loads(raw)
        body = envelope.get("body") if isinstance(envelope, dict) else None
        payload = _canonical(body) if isinstance(body, dict) else None
        return (envelope if isinstance(envelope, dict) else None), (payload is None or bool(predicate(payload)))
    except (ValueError, TypeError):
        return None, True


def purge_matching(
    storedir: Path,
    scopes,
    project_id,
    branch_id,
    predicate,
    *,
    strict: bool = False,
    timeout_seconds: float = 1.0,
    epoch_step: tuple[int, int] | None = None,
) -> int:
    """Unlink staged envelopes in matching scope/project/branch whose body satisfies ``predicate``."""
    directory = extended_path(safe_path(storedir / _DIR))
    if not directory.is_dir():
        return 0
    removed = 0
    first_error: OSError | None = None
    db_file = storedir / "memory.sqlite3"
    with advisory_file_lock(directory / "staging.lock", timeout_seconds=timeout_seconds):
        for path in pending_paths(storedir, scopes, project_id, branch_id):
            try:
                raw = _read_with_retry(path)
                if raw is None:
                    continue
                envelope, should_unlink = _eval_staged_envelope(raw, predicate)
                if should_unlink:
                    _unlink_with_retry(path)
                    removed += 1
                else:
                    access_source = db_file if db_file.exists() else path
                    _stamp_checked_epoch(path, envelope, epoch_step, access_source)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        _prune_tmp_files(directory)
    if strict and first_error is not None:
        raise first_error
    return removed
