"""Local Codex pre-tool witnesses joined to retained rollout occurrences.

The disposable files contain locators, occurrence ids, argument digests,
verified turn-opener anchors and non-sensitive symbolic refusal codes, never
source bodies or scope grants. SQLite remains the source authority. Unknown
native layouts and clients without both public hooks refuse binding.
"""

import json
import os
import time
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, NoReturn
from uuid import uuid4

from scope_recall.contracts import ContractError
from scope_recall.core.backup_primitives import atomic_write
from scope_recall.core.entry_control import refuse_unbound_mutation
from scope_recall.core.file_lock import advisory_file_lock

from ...host_registry import HOSTS
from ..request_binding import bind_source
from ..shared_entries import is_remote_network_path_str, is_untrusted_sessions_root, strip_extended_drive_prefix
from . import transcript
from .boundary import host_source_key
from .config import SharedClientConfig
from .record_reader import RecordLines

_MAX_STATE_OPENERS = 64
_ROLLOUT_HEAD_BYTES = 4096

REFUSAL_REASONS = frozenset(
    {
        "duplicate_user_occurrence",
        "incomplete_rollout_tail",
        "invalid_history_sequence",
        "invalid_mcp_meta",
        "invalid_rollout_offset",
        "invalid_rollout_rows",
        "invalid_tool_input",
        "local_account_unattested",
        "missing_mcp_meta",
        "missing_pretool_witness",
        "no_attested_user_occurrence",
        "parent_tool_mismatch",
        "parent_tool_missing",
        "pretool_state_mismatch",
        "record_unreadable",
        "rollout_line_exceeds_read_budget",
        "sessions_outside_trusted_root",
        "sessions_root_untrusted",
        "source_not_bound",
        "stale_witness",
        "truncated_turn_opener_unknown",
        "turn_mismatch",
    }
)


class _BindingRefusal(Exception):
    """Internal non-sensitive refusal code, always translated to opaque ACCESS_DENIED externally."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _refuse(reason: str) -> NoReturn:
    raise _BindingRefusal(reason)


def _path(config, session):
    home = config.home if isinstance(config, SharedClientConfig) else config.data_directory
    return home / "scope-recall" / "native-requests" / (sha256(session.encode()).hexdigest() + ".json")


def _load(path) -> dict[str, Any]:
    for attempt in range(4):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except PermissionError:
            if attempt == 3:
                return {}
            time.sleep(0.01 * (attempt + 1))
        except (OSError, ValueError):
            return {}
    return {}


def _save(path: Path, state: dict[str, Any]) -> None:
    atomic_write(path, json.dumps(state).encode("utf-8"))


def _preserved_diagnostics(state: dict[str, Any]) -> dict[str, Any]:
    """Carry non-sensitive refusal diagnostics and verified turn-opener anchors across lifecycle resets."""
    kept: dict[str, Any] = {}
    refusal = state.get("last_refusal")
    if type(refusal) is str and refusal in REFUSAL_REASONS:
        kept["last_refusal"] = refusal
    for key in ("opener_record", "opener_head", "opener_head_len", "turn_openers", "turn_cwds"):
        if key in state:
            kept[key] = state[key]
    return kept


def _digest(args):
    # Null optionals and request ids have no authorization semantics. All
    # effect-bearing fields still match the native tool invocation exactly.
    if not isinstance(args, dict):
        _refuse("invalid_tool_input")
    normalized = {key: value for key, value in args.items() if value is not None and key != "request_id"}
    return sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _rollout_head(path: Path, length: int = _ROLLOUT_HEAD_BYTES) -> tuple[str, int]:
    try:
        with path.open("rb") as stream:
            data = stream.read(length)
        if not data:
            _refuse("record_unreadable")
        return sha256(data).hexdigest(), len(data)
    except OSError:
        _refuse("record_unreadable")


def _is_compaction_marker(row: dict[str, Any]) -> bool:
    """Codex native compaction response items may omit metadata and carry no history_sequence."""
    payload = row.get("payload")
    return (
        row.get("type") == "response_item"
        and row.get("metadata") is None
        and isinstance(payload, dict)
        and payload.get("type") == "compaction"
        and payload.get("role") is None
    )


def _read_tail_window_bytes(path: Path, start: int, size: int) -> bytes:
    """Read [start, size) bytes and trim a leading partial line without dropping a line starting at ``start``."""
    try:
        with path.open("rb") as stream:
            offset = start - 1 if start else 0
            if offset:
                stream.seek(offset)
            raw = stream.read(size - offset)
    except OSError:
        _refuse("record_unreadable")
    if not raw.endswith(b"\n"):
        _refuse("incomplete_rollout_tail")
    if not start:
        return raw
    if raw[:1] == b"\n":
        return raw[1:]
    _cut, sep, trimmed = raw.partition(b"\n")
    if not sep or not trimmed:
        _refuse("rollout_line_exceeds_read_budget")
    return trimmed


def _verified_rollout_path(config, record, session) -> Path:
    """Validate trusted sessions root and path bounds before opening any rollout file."""
    raw_record = os.fspath(record) if isinstance(record, (str, Path)) else ""
    if not raw_record:
        _refuse("record_unreadable")
    if is_remote_network_path_str(raw_record):
        _refuse("sessions_outside_trusted_root")
    trusted_resolved: Path | None = None
    if isinstance(config, SharedClientConfig):
        trusted_root = config.trusted_sessions_root
        if is_untrusted_sessions_root(trusted_root):
            _refuse("sessions_root_untrusted")
        candidate = Path(raw_record)
        if not candidate.is_absolute() or is_untrusted_sessions_root(candidate):
            _refuse("sessions_outside_trusted_root")
        try:
            trusted_resolved = strip_extended_drive_prefix(trusted_root.resolve())
            in_root = strip_extended_drive_prefix(candidate.resolve()).is_relative_to(trusted_resolved)
        except OSError:
            in_root = False
        if not in_root:
            _refuse("sessions_outside_trusted_root")
    path = transcript.codex_record_path(raw_record, session)
    if path is None:
        _refuse("record_unreadable")
    if trusted_resolved is not None:
        try:
            in_root = strip_extended_drive_prefix(path.resolve()).is_relative_to(trusted_resolved)
        except OSError:
            in_root = False
        if not in_root:
            _refuse("sessions_outside_trusted_root")
    return path


def _rows_window(config, record, session, *, through=None) -> tuple[list[dict[str, Any]], int, bool, Path]:
    """Read a bounded tail window (<= READ_BYTES) from an attested rollout inside the trusted sessions root."""
    path = _verified_rollout_path(config, record, session)
    try:
        file_size = path.stat().st_size
    except OSError:
        _refuse("record_unreadable")
    size = file_size if through is None else through
    if type(size) is not int or not 0 < size <= file_size:
        _refuse("invalid_rollout_offset")
    start = max(0, size - transcript.READ_BYTES)
    truncated = start > 0
    raw = _read_tail_window_bytes(path, start, size)
    try:
        rows = [json.loads(line) for line in raw.splitlines()]
    except (UnicodeError, ValueError, RecursionError):
        _refuse("invalid_rollout_rows")
    if any(
        not isinstance(row, dict)
        or (
            row.get("type") == "response_item"
            and not _is_compaction_marker(row)
            and (not isinstance(row.get("payload"), dict) or not isinstance(row.get("metadata"), dict))
        )
        for row in rows
    ):
        _refuse("invalid_rollout_rows")
    return rows, size, truncated, path


def _rows(config, record, session, *, through=None):
    try:
        rows, size, _truncated, _path = _rows_window(config, record, session, through=through)
    except _BindingRefusal:
        refuse_unbound_mutation()
    return rows, size


def _latest_checked(rows):
    """Select the last user boundary, refusing ambiguous ordering or provenance."""
    latest = None
    sequences, occurrences, orders = set(), set(), set()
    previous = 0
    for row in rows:
        if _is_compaction_marker(row):
            # Compaction starts a new sequence epoch; reset monotonicity state without mixing segments.
            previous = 0
            sequences.clear()
            latest = None
            continue
        if row.get("type") != "response_item":
            continue
        payload, meta = row.get("payload", {}), row.get("metadata", {})
        sequence = meta.get("history_sequence")
        if type(sequence) is not int or sequence <= previous or sequence in sequences:
            _refuse("invalid_history_sequence")
        previous = sequence
        sequences.add(sequence)
        if payload.get("role") != "user":
            continue
        latest = transcript.codex_user_occurrence(row)
        if latest is None:
            continue
        if latest[0] in occurrences or (latest[2], latest[4]) in orders:
            _refuse("duplicate_user_occurrence")
        occurrences.add(latest[0])
        orders.add((latest[2], latest[4]))
    if latest is None:
        _refuse("no_attested_user_occurrence")
    return latest


def _latest(rows):
    try:
        return _latest_checked(rows)
    except _BindingRefusal:
        refuse_unbound_mutation()


def _turn_complete_in_window(rows: list[dict[str, Any]], turn: str, latest_sequence: int) -> bool:
    """Return True only when the bounded tail window provably starts before ``turn`` began."""
    saw_compaction = False
    first_seq: int | None = None
    first_turn: str | None = None
    for row in rows:
        if row.get("type") != "response_item":
            continue
        if _is_compaction_marker(row):
            saw_compaction = True
            continue
        meta = row.get("metadata")
        seq = meta.get("history_sequence") if isinstance(meta, dict) else None
        if type(seq) is int and first_seq is None:
            first_seq = seq
        payload = row.get("payload")
        passthrough = payload.get("internal_chat_message_metadata_passthrough") if isinstance(payload, dict) else None
        row_turn = passthrough.get("turn_id") if isinstance(passthrough, dict) else None
        if type(row_turn) is str and row_turn and first_turn is None:
            first_turn = row_turn
            break
    if not saw_compaction and first_seq == 1 and (first_turn is None or first_turn == turn):
        return True
    return first_turn is not None and first_turn != turn


def _anchor_matches(state: dict[str, Any], record: str | None, record_path: Path | None) -> bool:
    """Verify the witness state's saved prefix hash matches the exact prefix length of ``record_path``."""
    if not record or record_path is None or state.get("opener_record") != record:
        return False
    saved_head = state.get("opener_head")
    saved_len = state.get("opener_head_len")
    if type(saved_head) is not str or not saved_head or type(saved_len) is not int:
        return False
    if not 1 <= saved_len <= _ROLLOUT_HEAD_BYTES:
        return False
    return _rollout_head(record_path, saved_len) == (saved_head, saved_len)


def _verified_turn_openers(
    state: dict[str, Any], record: str | None, record_path: Path | None
) -> dict[str, str | None]:
    """Return self-anchored turn openers stored in this session's witness state for the same rollout."""
    if not _anchor_matches(state, record, record_path):
        return {}
    raw = state.get("turn_openers")
    if not isinstance(raw, dict):
        return {}
    kept: dict[str, str | None] = {}
    for turn, opener in raw.items():
        if (
            type(turn) is str
            and turn
            and len(turn) <= 240
            and (opener is None or (type(opener) is str and opener and len(opener) <= 100))
        ):
            kept[turn] = opener
    return kept


def _verified_turn_cwds(state: dict[str, Any], record: str | None, record_path: Path | None) -> dict[str, str]:
    """Return host-attested turn directories anchored to the same rollout prefix."""
    if not _anchor_matches(state, record, record_path):
        return {}
    raw = state.get("turn_cwds")
    if not isinstance(raw, dict):
        return {}
    return {
        turn: cwd
        for turn, cwd in raw.items()
        if type(turn) is str and turn and len(turn) <= 240 and type(cwd) is str and 0 < len(cwd) <= 8192
    }


def _row_directory_and_target(
    rows: list[dict[str, Any]], latest: tuple[str, str, str, int, int, str]
) -> tuple[str | None, bool, dict[str, Any] | None]:
    """Track host-attested directory changes with ``RecordPage.observe_directory`` through ``latest``."""
    tracker = transcript.RecordPage(0, None)
    profile = HOSTS["codex"]
    target_row: dict[str, Any] | None = None
    for index, row in enumerate(rows, start=1):
        tracker.observe_directory(index, row, profile, visible=False)
        if row.get("type") == "response_item" and transcript.codex_user_occurrence(row) == latest:
            target_row = row
            break
    saw_dir = len(tracker.directories) > 1
    directory = tracker.directories[-1][1] if saw_dir else None
    return directory, saw_dir, target_row


def _record_turn_anchors(
    state: dict[str, Any],
    record: str,
    record_path: Path,
    rows: list[dict[str, Any]],
    latest: tuple[str, str, str, int, int, str],
    truncated: bool,
    dir_state: tuple[str | None, bool],
) -> None:
    """Persist verified opener and host-attested directory anchors for ``latest`` inside the witness state."""
    turn, latest_seq = latest[2], latest[3]
    directory, saw_dir = dir_state
    same_anchor = _anchor_matches(state, record, record_path)
    openers = _verified_turn_openers(state, record, record_path) if same_anchor else {}
    cwds = _verified_turn_cwds(state, record, record_path) if same_anchor else {}
    changed = False
    if not truncated or _turn_complete_in_window(rows, turn, latest_seq):
        if turn not in openers:
            by_msg = transcript.codex_openers(rows)
            openers[turn] = next((msg for msg, t in by_msg.items() if t == turn), None)
            if len(openers) > _MAX_STATE_OPENERS:
                openers = dict(list(openers.items())[-_MAX_STATE_OPENERS:])
        changed = True
    if saw_dir:
        if directory is None:
            cwds.pop(turn, None)
        else:
            cwds[turn] = directory
            if len(cwds) > _MAX_STATE_OPENERS:
                cwds = dict(list(cwds.items())[-_MAX_STATE_OPENERS:])
        changed = True
    if not changed:
        return
    if not same_anchor:
        head_hash, head_len = _rollout_head(record_path)
        state["opener_record"] = record
        state["opener_head"] = head_hash
        state["opener_head_len"] = head_len
    state["turn_openers"] = openers
    state["turn_cwds"] = cwds


def _occurrence_is_opener(
    rows: list[dict[str, Any]],
    occurrence: tuple[str, str, str, int, int, str],
    *,
    truncated: bool = False,
    state: dict[str, Any] | None = None,
    record: str | None = None,
    record_path: Path | None = None,
) -> bool | None:
    turn = occurrence[2]
    if not truncated or _turn_complete_in_window(rows, turn, occurrence[3]):
        return transcript.codex_openers(rows).get(occurrence[0]) == turn
    openers = _verified_turn_openers(state or {}, record, record_path)
    return (openers[turn] == occurrence[0]) if turn in openers else None


def _source_key(
    config,
    session,
    occurrence,
    rows,
    *,
    truncated: bool = False,
    state: dict[str, Any] | None = None,
    record: str | None = None,
    record_path: Path | None = None,
):
    opener = _occurrence_is_opener(
        rows, occurrence, truncated=truncated, state=state, record=record, record_path=record_path
    )
    if opener is None:
        _refuse("truncated_turn_opener_unknown")
    return host_source_key(
        host="codex",
        installation_id=config.installation_id,
        session_id=session,
        event_kind="user" if opener else "record",
        event_id=occurrence[2] if opener else occurrence[0],
    )


def _capture_bound_occurrence(
    hook,
    session: str,
    audience,
    payload: dict[str, Any],
    deadline: float,
    target_row: dict[str, Any] | None,
    directory: str | None,
    opener_turn: str | None,
) -> None:
    """Capture the single verified current user occurrence without scanning earlier rollout backlog."""
    if target_row is None:
        return
    entry = transcript.codex_said(target_row)
    if entry is None:
        return
    entry = replace(entry, cwd=directory, prompt_id=opener_turn, native_occurrence=True)
    hook.record_reader.read(
        session, audience, payload, deadline, remote=RecordLines(0, [(0, entry)], require_persisted=True)
    )


def _record_pretool_call(state: dict[str, Any], payload: dict[str, Any], latest, through: int) -> None:
    call, name = payload.get("tool_use_id"), payload.get("tool_name")
    calls = state.get("calls", {})
    if (
        state.get("occurrence") != list(latest[:5])
        or state.get("turn") != latest[2]
        or state.get("record") != payload.get("transcript_path")
        or type(call) is not str
        or not call
        or type(name) is not str
        or not name
        or not isinstance(calls, dict)
        or len(calls) >= 128
    ):
        _refuse("pretool_state_mismatch")
    calls[call] = None if call in calls else dict(name=name, digest=_digest(payload.get("tool_input")), through=through)
    state["calls"] = calls
    state.pop("last_refusal", None)


def _record_refusal(path: Path, lock_path: Path, generation: str | None, reason: str | None) -> None:
    """Briefly acquire the witness lock to record or clear ``last_refusal`` if ``generation`` still matches."""
    with advisory_file_lock(lock_path, timeout_seconds=0.2):
        state = _load(path)
        if generation is not None and state.get("generation") != generation:
            return
        if reason is None:
            if "last_refusal" not in state:
                return
            state.pop("last_refusal", None)
        else:
            state["last_refusal"] = reason
        _save(path, state)


def observe(hook, event, session, audience, payload, deadline):
    """Observe public native hooks without emitting model context or blocking output."""
    path = _path(hook.config, session)
    lock_path = path.with_suffix(".lock")
    if event in {"SessionStart", "UserPromptSubmit", "Stop", "Interrupt", "SessionEnd"}:
        with advisory_file_lock(lock_path, timeout_seconds=0.2):
            state = _load(path)
            _save(path, dict(generation=uuid4().hex, calls={}, **_preserved_diagnostics(state)))
        return
    if event not in {"PreModelRequest", "PreToolUse"}:
        return
    if event == "PreToolUse" and payload.get("tool_name") not in {
        "mcp__" + server + "__" + tool
        for server in ("scope-recall", "scope_recall")
        for tool in ("revise", "forget", "propose_memory")
    }:
        with advisory_file_lock(lock_path, timeout_seconds=0.2):
            state = _load(path)
            calls = state.get("calls")
            if isinstance(calls, dict) and payload.get("tool_use_id") in calls:
                calls[payload["tool_use_id"]] = None
                _save(path, state)
        return

    generation: str | None = None
    prev: dict[str, Any] = {}
    if event == "PreModelRequest":
        generation = uuid4().hex
        with advisory_file_lock(lock_path, timeout_seconds=0.2):
            prev = _load(path)
            _save(path, dict(generation=generation, calls={}, **_preserved_diagnostics(prev)))

    # Perform bounded rollout reading outside the short witness lock so concurrent hooks/MCP never time out on 0.2s.
    dir_state: tuple[str | None, bool] = (None, False)
    try:
        record_arg = payload.get("transcript_path")
        rows, through, truncated, record_path = _rows_window(hook.config, record_arg, session)
        latest = _latest_checked(rows)
        if latest[2] != payload.get("turn_id"):
            _refuse("turn_mismatch")
        if event == "PreModelRequest":
            opener = _occurrence_is_opener(
                rows, latest, truncated=truncated, state=prev, record=record_arg, record_path=record_path
            )
            directory, saw_dir, target_row = _row_directory_and_target(rows, latest)
            if truncated and not saw_dir:
                directory = _verified_turn_cwds(prev, record_arg, record_path).get(latest[2])
            dir_state = (directory, saw_dir)
            if opener is not None:
                _capture_bound_occurrence(
                    hook, session, audience, payload, deadline, target_row, directory, latest[2] if opener else None
                )
    except _BindingRefusal as exc:
        _record_refusal(path, lock_path, generation, exc.reason)
        refuse_unbound_mutation()

    with advisory_file_lock(lock_path, timeout_seconds=0.2):
        state = _load(path)
        try:
            if event == "PreModelRequest":
                if state.get("generation") != generation:
                    return  # A newer lifecycle event already superseded this request.
                record_str = payload["transcript_path"]
                _record_turn_anchors(state, record_str, record_path, rows, latest, truncated, dir_state)
                state.pop("last_refusal", None)
                state.update(record=record_str, occurrence=list(latest[:5]), turn=latest[2])
            else:
                _record_pretool_call(state, payload, latest, through)
            _save(path, state)
        except _BindingRefusal as exc:
            state["last_refusal"] = exc.reason
            _save(path, state)
            refuse_unbound_mutation()


def _parent(rows, item, turn, latest):
    active_rows = rows
    for idx in range(len(rows) - 1, -1, -1):
        if _is_compaction_marker(rows[idx]):
            active_rows = rows[idx + 1 :]
            break
    found = [
        row for row in active_rows if row.get("type") == "response_item" and row.get("payload", {}).get("id") == item
    ]
    if len(found) != 1:
        _refuse("parent_tool_missing")
    row = found[0]
    payload, meta = row["payload"], row.get("metadata")
    if not isinstance(meta, dict):
        _refuse("parent_tool_mismatch")
    watermark, sequence = meta.get("sampled_through_sequence"), meta.get("history_sequence")
    passthrough = payload.get("internal_chat_message_metadata_passthrough")
    if (
        payload.get("type") not in {"custom_tool_call", "function_call"}
        or not isinstance(passthrough, dict)
        or passthrough.get("turn_id") != turn
        or meta.get("client_authored") is not False
        or type(watermark) is not int
        or type(sequence) is not int
        or not latest[3] <= watermark < sequence
        or not any(
            isinstance(candidate.get("metadata"), dict) and candidate["metadata"].get("history_sequence") == watermark
            for candidate in active_rows
        )
    ):
        _refuse("parent_tool_mismatch")


@contextmanager
def request_context(server, ctx, tool, body, context):
    """Consume one actual pre-tool witness before entering the public Core call."""
    bound = None
    try:
        with _request_context(server, ctx, tool, body, context) as bound:
            yield bound
    except ContractError:
        # ContractError subclasses ValueError, so catch it before the handler
        # below. Once a verified binding exists, its concrete refusal stays
        # safe to expose; before that, native binding details stay opaque.
        if bound is not None:
            raise
        refuse_unbound_mutation()
    except (_BindingRefusal, OSError, ValueError, TypeError, KeyError, AttributeError, TimeoutError):
        refuse_unbound_mutation()


def _consume_witness(
    path: Path, lock_path: Path, tool: str, body: Any, call: str, turn_id: object
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Atomically verify and consume a single-use PreToolUse witness under a short lock."""
    with advisory_file_lock(lock_path, timeout_seconds=0.2):
        state = _load(path)
        calls = state.get("calls")
        witness = calls.get(call) if isinstance(calls, dict) else None
        if (
            not isinstance(witness, dict)
            or state.get("turn") != turn_id
            or witness.get("name") not in {"mcp__scope-recall__" + tool, "mcp__scope_recall__" + tool}
            or witness.get("digest") != _digest(body)
        ):
            if witness is not None or not state.get("last_refusal"):
                state["last_refusal"] = "missing_pretool_witness"
                _save(path, state)
            _refuse("missing_pretool_witness")
        state["calls"][call] = None
        _save(path, state)
        return dict(state), dict(witness)


@contextmanager
def _request_context(server, ctx, tool, body, context):
    if (
        not HOSTS[server.host].native_write_witness
        or not isinstance(server.config, SharedClientConfig)
        or not server.config.local_account_attested
    ):
        _refuse("local_account_unattested")
    meta = getattr(ctx.request_context, "meta", None)
    if not isinstance(meta, dict):
        _refuse("missing_mcp_meta")
    session, call, item = meta.get("threadId"), meta.get("callId"), meta.get("itemId")
    turn_meta = meta.get("x-codex-turn-metadata")
    if (
        type(session) is not str
        or not session
        or type(call) is not str
        or not call
        or type(item) is not str
        or not item
        or not isinstance(turn_meta, dict)
        or turn_meta.get("thread_id") != session
        or turn_meta.get("session_id") != session
        or meta.get("sessionId") != session
    ):
        _refuse("invalid_mcp_meta")
    path = _path(server.config, session)
    lock_path = path.with_suffix(".lock")
    # Phase 1: hold the witness lock only long enough to atomically consume this single-use call witness.
    state, witness = _consume_witness(path, lock_path, tool, body, call, turn_meta.get("turn_id"))
    generation = state.get("generation")
    record = state.get("record")
    expected_turn = state.get("turn")
    # Phase 2: rollout reads, source binding, and the yielded SQLite transaction run outside the witness lock
    # so concurrent MCP calls never contend on 0.2s and Interrupt/UserPromptSubmit can revoke ``generation``.
    try:
        rows, _through, truncated, record_path = _rows_window(
            server.config, record, session, through=witness.get("through")
        )
        latest = _latest_checked(rows)
        if state.get("occurrence") != list(latest[:5]):
            _refuse("stale_witness")
        _parent(rows, item, expected_turn, latest)
        active = [True]

        def live():
            try:
                current = _load(path)
                now, _size, _now_trunc, _now_path = _rows_window(server.config, record, session)
                return active[0] and current.get("generation") == generation and _latest_checked(now)[:5] == latest[:5]
            except _BindingRefusal:
                return False

        source_key = _source_key(
            server.config,
            session,
            latest,
            rows,
            truncated=truncated,
            state=state,
            record=record,
            record_path=record_path,
        )
        try:
            bound = bind_source(
                server.core,
                context,
                source_key,
                latest[5],
                latest[0] + ":" + latest[1],
                live,
            )
        except ContractError:
            _refuse("source_not_bound")
    except _BindingRefusal as exc:
        _record_refusal(path, lock_path, generation if type(generation) is str else None, exc.reason)
        raise
    if "last_refusal" in state:
        try:
            _record_refusal(path, lock_path, generation if type(generation) is str else None, None)
        except (OSError, TimeoutError):
            pass
    try:
        yield bound
    finally:
        active[0] = False
