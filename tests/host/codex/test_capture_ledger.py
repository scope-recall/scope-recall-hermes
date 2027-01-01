"""Synthetic ledger recovery after incomplete hook executions, with privacy and deduplication."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.clients.ledger import reconcile_store
from scope_recall.adapters.shared_entries import attach_shared_record, client_entry_record
from scope_recall.contracts import ContractError

from tests.host.codex.test_shared_client import NOW, store


@pytest.fixture(params=["codex", "claude-code", "workbuddy"])
def ledger_client(store, tmp_path, request):
    root, _homes, _client, scope = store
    host = request.param
    home = tmp_path / f"TEST-{host}-ledger"
    attach_shared_record(
        root,
        client_entry_record(
            host=host,
            home=home,
            entry_id="ledger-client",
            display_name="Synthetic ledger",
            attached_at=NOW,
            allowed_scope_ids=[scope],
            writable_scope_ids=[scope],
            capture_scope_id=scope,
        ),
        now=NOW,
    )
    session = "TEST-ledger-session"
    if host == "codex":
        record = home / "sessions/2026/10/01" / f"rollout-TEST-{session}.jsonl"
        rows = [dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path)), timestamp=NOW)]
        for role, text in [
            ("user", "TEST public <private>hidden segment</private> retained"),
            ("assistant", "TEST reply"),
        ]:
            rows.append(
                dict(
                    timestamp=NOW,
                    type="response_item",
                    payload=dict(
                        type="message",
                        role=role,
                        content=[dict(type="input_text" if role == "user" else "output_text", text=text)],
                    ),
                )
            )
    else:
        record = home / "projects/TEST-workspace" / f"{session}.jsonl"
        rows = [
            dict(
                type=role,
                uuid=f"TEST-{role}",
                timestamp=NOW,
                origin=dict(kind="human"),
                message=dict(role=role, content=text),
            )
            for role, text in [
                ("user", "TEST public <private>hidden segment</private> retained"),
                ("assistant", "TEST reply"),
            ]
        ]
        if host == "workbuddy":
            rows = [
                dict(
                    type="message",
                    sessionId=session,
                    id=f"TEST-{role}",
                    timestamp=NOW,
                    role=role,
                    content=[
                        dict(
                            type="input_text" if role == "user" else "output_text",
                            text=f"<user_query>{text}</user_query>" if role == "user" else text,
                        )
                    ],
                )
                for role, text in [
                    ("user", "TEST public <private>hidden segment</private> retained"),
                    ("assistant", "TEST reply"),
                ]
            ]
    record.parent.mkdir(parents=True)
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = load_shared_client(home, host)
    return root, config, session, record


def _sources(root):
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        return db.execute(
            "SELECT role,content FROM source_events WHERE entry_id='ledger-client' ORDER BY rowid"
        ).fetchall()


def test_explicit_session_replay_previews_without_writing(ledger_client, tmp_path, capsys):
    """A host's external records can be previewed before they are replayed."""
    import os

    from scope_recall.adapters.clients.transcript import Cursor
    from scope_recall.maintenance.cli import main

    root, config, _session, record = ledger_client
    records = tmp_path / ("sessions" if config.host == "codex" else "projects")
    target = records / record.relative_to(config.home / records.name)
    target.parent.mkdir(parents=True)
    target.write_bytes(record.read_bytes())
    cursor = Cursor(config.home, _session, record)
    cursor.save(0)
    cursor.save_state(last_error_code=None, size=0)
    saved_cursor = cursor.path.read_bytes()
    args = [
        "replay-sessions",
        "--host",
        config.host,
        "--instance-root",
        str(config.home),
        "--records",
        str(records),
        "--since",
        NOW,
        "--json",
    ]
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        assert main(args) == 0
        assert db.execute("PRAGMA data_version").fetchone()[0] == version
    preview = json.loads(capsys.readouterr().out)
    assert preview["sessions"] == 1
    assert preview["events"] == 2
    assert not _sources(root)
    original = target.read_bytes()
    stamp = target.stat()
    altered = original.replace(b"TEST reply", b"TEST rerly")
    assert altered != original and len(altered) == len(original)
    target.write_bytes(altered)
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) != 0
    capsys.readouterr()
    assert not _sources(root)
    target.write_bytes(original)
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    target.write_bytes(original + b"{}\n")
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) != 0
    capsys.readouterr()
    assert not _sources(root)
    target.write_bytes(original)
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 2
    assert len(_sources(root)) == 2
    assert cursor.path.read_bytes() == saved_cursor
    assert main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["preview_id"] == preview["preview_id"]
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 0
    assert cursor.path.read_bytes() == saved_cursor
    reconcile_store(config.to_binding(), seconds=10)
    assert len(_sources(root)) == 2
    assert (
        main(
            [
                "replay-sessions",
                "--host",
                config.host,
                "--instance-root",
                str(config.home),
                "--records",
                str(config.home),
                "--since",
                NOW,
                "--json",
            ]
        )
        != 0
    )


def test_explicit_replay_respects_authorization_and_private_history(store, tmp_path, capsys):
    """External Claude records cannot import earlier or private speech, and secrets are masked."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.identity import resolve_runtime_audience, stored_session_id, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance
    from scope_recall.maintenance.cli import main

    root, _homes, home, _scope = store
    config = load_shared_client(home, "claude-code")
    records = tmp_path / "TEST-claude-config" / "projects"
    folder = records / "TEST-project"
    folder.mkdir(parents=True)
    private_session = "TEST-private"
    clock = SimpleNamespace(utc_now=lambda: "2026-09-24T20:01:00Z", monotonic=time.monotonic)
    core = MemoryCore(CoreConfig(config.to_binding()), clock=clock)
    context = trusted_context(config, resolve_runtime_audience(config, str(home)), session_id=private_session)
    owner = MemoryManagement(core, InstallationMaintenance(context))
    owner.private_on(target="session", session=stored_session_id(config, private_session))
    clock.utc_now = lambda: "2026-09-24T20:03:00Z"
    owner.private_off(target="session", session=stored_session_id(config, private_session))
    for session, stamp, content in (
        ("TEST-before", "2026-09-24T19:59:00Z", "TEST before authorization"),
        (private_session, "2026-09-24T20:02:00Z", "TEST private message"),
        ("TEST-normal", "2026-09-24T20:04:00Z", "TEST token sk-abcdefghijklmnopqrstuvwx"),
    ):
        row = dict(
            type="user",
            uuid=session,
            timestamp=stamp,
            origin=dict(kind="human"),
            message=dict(role="user", content=content),
        )
        (folder / f"{session}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    args = [
        "replay-sessions",
        "--host",
        "claude-code",
        "--instance-root",
        str(home),
        "--records",
        str(records),
        "--since",
        "2026-09-24T19:00:00Z",
        "--json",
    ]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["sessions"] == 1
    assert preview["events"] == 1
    assert preview["rejected"] == {"before_authorization": 1, "private_mode": 1}
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        assert not db.execute("SELECT content FROM source_events WHERE entry_id='claude-code'").fetchall()
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 1
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = db.execute("SELECT content FROM source_events WHERE entry_id='claude-code'").fetchall()
    assert len(rows) == 1
    assert "abcdefghijklmnopqrstuvwx" not in rows[0][0]


@pytest.mark.parametrize("failure", ["DEADLINE_EXCEEDED", "SCHEMA_UNSUPPORTED"])
def test_worker_recovers_rejected_hook_and_replays_idempotently(ledger_client, monkeypatch, failure):
    root, config, session, record = ledger_client
    with closing(CodexHookHandler(config)) as hook:

        def rejected(*args, **kwargs):
            raise ContractError(failure, "upgrade_in_progress" if failure == "SCHEMA_UNSUPPORTED" else None)

        monkeypatch.setattr(hook.core, "record_host_event", rejected)
        hook.handle_payload(
            dict(
                hook_event_name="Stop",
                session_id=session,
                turn_id="TEST-turn",
                prompt_id="TEST-turn",
                cwd=str(config.home),
                transcript_path=str(record),
                last_assistant_message="TEST reply",
            ),
            local_record=False,
        )
    assert not _sources(root)
    result = reconcile_store(config.to_binding(), seconds=10)
    assert result.get("completed") == 1, result
    assert _sources(root) == [("user", "TEST public  retained"), ("assistant", "TEST reply")]
    reconcile_store(config.to_binding(), seconds=10)
    assert len(_sources(root)) == 2


def test_worker_reads_session_even_when_no_end_hook_ran(ledger_client):
    root, config, _session, _record = ledger_client
    assert not _sources(root)
    reconcile_store(config.to_binding(), seconds=10)
    assert len(_sources(root)) == 2
    assert all("hidden" not in text for _role, text in _sources(root))


def test_worker_respects_closed_private_interval_on_late_replay(ledger_client):
    from types import SimpleNamespace

    from scope_recall.adapters.clients.identity import resolve_runtime_audience, stored_session_id, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    root, config, session, _record = ledger_client
    clock = SimpleNamespace(utc_now=lambda: "2026-09-24T19:59:00Z", monotonic=time.monotonic)
    core = MemoryCore(CoreConfig(config.to_binding()), clock=clock)
    context = trusted_context(config, resolve_runtime_audience(config, str(config.home)), session_id=session)
    owner = MemoryManagement(core, InstallationMaintenance(context))
    owner.private_on(target="session", session=stored_session_id(config, session))
    clock.utc_now = lambda: "2026-09-24T20:01:00Z"
    owner.private_off(target="session", session=stored_session_id(config, session))
    result = reconcile_store(config.to_binding(), seconds=10)
    assert result.get("completed") == 1, result
    assert not _sources(root)


def test_worker_recovers_after_hook_process_is_killed(ledger_client):
    import queue
    import subprocess
    import sys
    import threading

    root, config, session, record = ledger_client
    program = """
import json, sys, time
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
config=load_shared_client(sys.argv[1],sys.argv[2])
hook=CodexHookHandler(config)
def stalled(*a,**k):
    print("CAPTURE_ENTERED",flush=True)
    time.sleep(60)
hook.core.record_host_event=stalled
hook.handle_payload(json.loads(sys.argv[3]),local_record=False)
"""
    payload = dict(
        hook_event_name="Stop",
        session_id=session,
        turn_id="TEST-turn",
        prompt_id="TEST-turn",
        cwd=str(config.home),
        transcript_path=str(record),
        last_assistant_message="TEST reply",
    )
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", program, str(config.home), config.host, json.dumps(payload)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        ready = queue.Queue()
        threading.Thread(target=lambda: ready.put(child.stdout.readline()), daemon=True).start()
        assert ready.get(timeout=15).strip() == b"CAPTURE_ENTERED"
        child.kill()
        child.wait(timeout=5)
        assert not _sources(root)
        reconcile_store(config.to_binding(), seconds=10)
        assert len(_sources(root)) == 2
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
        child.stdout.close()
        child.stderr.close()


def test_rollout_internal_analysis_is_not_visible_evidence():
    from scope_recall.adapters.clients.transcript import codex_said

    row = dict(
        type="response_item",
        timestamp=NOW,
        payload=dict(
            type="message",
            role="assistant",
            channel="analysis",
            content=[dict(type="output_text", text="TEST internal thought")],
        ),
    )
    assert codex_said(row) is None


def test_wire_records_omit_private_spans():
    from scope_recall.adapters.clients.remote_client import _visible_payload
    from scope_recall.adapters.clients.transcript import Said, said_to_wire

    text = "TEST public <private>hidden segment</private> retained"
    assert "hidden" not in json.dumps(said_to_wire(Said("TEST-entry", "user", text, NOW)))
    assert "hidden" not in json.dumps(
        _visible_payload(dict(prompt=text, last_assistant_message=text, record=[dict(text=text)]))
    )


def test_wire_record_keeps_removed_span_count_without_private_text():
    from scope_recall.adapters.clients.remote_client import _visible_payload
    from scope_recall.adapters.clients.transcript import Said, said_to_wire

    text = "TEST visible <private>TEST hidden</private> end"
    wire = said_to_wire(Said("TEST-entry", "user", text, NOW))
    assert wire["private_spans_removed"] == 1
    payload = _visible_payload(dict(prompt=text))
    assert payload["scope_recall_private_spans_removed"] == 1
    assert "TEST hidden" not in json.dumps((wire, payload))


def test_local_rollout_is_discovered_after_hook_died_before_locator(installed, tmp_path, monkeypatch):
    from datetime import UTC, datetime, timedelta

    config, _core, _clock, project = installed
    native = tmp_path / "TEST-native-codex"
    monkeypatch.setenv("CODEX_HOME", str(native))
    record = native / "sessions/2026/11/01/rollout-TEST-local.jsonl"
    record.parent.mkdir(parents=True)
    stamp = (datetime.now(UTC) + timedelta(seconds=1)).isoformat()
    rows = [
        dict(type="session_meta", timestamp=stamp, payload=dict(id="TEST-local", cwd=str(project))),
        dict(
            type="response_item",
            timestamp=stamp,
            payload=dict(type="message", role="user", content=[dict(type="input_text", text="TEST local recovered")]),
        ),
    ]
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = reconcile_store(config.to_binding(), seconds=10)
    assert result.get("completed") == 1, result
    with closing(sqlite3.connect(config.data_directory / "memory.sqlite3")) as db:
        assert db.execute("SELECT content FROM source_events").fetchall() == [("TEST local recovered",)]


def test_given_up_ledger_reopens_only_through_explicit_recovery(ledger_client):
    from scope_recall.adapters.clients.ledger import retry_given_up
    from scope_recall.adapters.clients.transcript import Cursor

    root, config, session, record = ledger_client
    cursor = Cursor(config.home, session, record)
    cursor.save(0)
    cursor.save_state(last_error_code="GAVE_UP|synthetic|25|replay|SCHEMA_UNSUPPORTED")
    assert reconcile_store(config.to_binding(), seconds=10).get("given_up") == 1
    assert not _sources(root)
    assert retry_given_up(config.to_binding(), limit=8, dry_run=True)["reopened"] == 0
    assert not _sources(root)
    assert retry_given_up(config.to_binding(), limit=8, dry_run=False)["reopened"] == 1
    reconcile_store(config.to_binding(), seconds=10)
    assert len(_sources(root)) == 2


def test_active_upgrade_lock_refuses_hook_and_ledger_recovers_after_release(ledger_client):
    import queue
    import subprocess
    import sys
    import threading

    from scope_recall.core.store_upgrade import UPGRADE_LOCK, UPGRADE_STATE, upgrade_in_progress

    root, config, session, record = ledger_client
    (root / UPGRADE_STATE).write_text(json.dumps({"status": "running"}), encoding="utf-8")
    code = (
        "import sys\nfrom pathlib import Path\n"
        "from scope_recall.core.file_lock import advisory_file_lock\n"
        "with advisory_file_lock(Path(sys.argv[1]), timeout_seconds=0):\n"
        "    print('UPGRADE_HELD', flush=True)\n    sys.stdin.buffer.read(1)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", code, str(root / UPGRADE_LOCK)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        ready = queue.Queue()
        threading.Thread(target=lambda: ready.put(child.stdout.readline()), daemon=True).start()
        assert ready.get(timeout=20).strip() == b"UPGRADE_HELD"
        assert upgrade_in_progress(root)
        with closing(CodexHookHandler(config)) as hook:
            hook.handle_payload(
                dict(
                    hook_event_name="UserPromptSubmit",
                    session_id=session,
                    turn_id="TEST-upgrade-turn",
                    prompt_id="TEST-upgrade-turn",
                    prompt="TEST public message",
                    cwd=str(config.home),
                    transcript_path=str(record),
                )
            )
            assert hook.diagnostics.capture_error_detail == "SCHEMA_UNSUPPORTED"
        assert not _sources(root)
        _out, error = child.communicate(input=b"x", timeout=10)
        assert child.returncode == 0, error
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        for stream in (child.stdin, child.stdout, child.stderr):
            stream.close()
    assert not upgrade_in_progress(root)
    assert reconcile_store(config.to_binding(), seconds=10).get("completed") == 1
    assert len(_sources(root)) == 2
    reconcile_store(config.to_binding(), seconds=10)
    assert len(_sources(root)) == 2


def test_uninstalled_local_client_does_not_create_a_replay_retry(tmp_path):
    from scope_recall.contracts import InstanceBinding

    binding = InstanceBinding("TEST-agent", "TEST-installation", tmp_path / "TEST-data", frozenset({"TEST-scope"}))
    assert reconcile_store(binding, seconds=1) == {}


def test_project_private_history_uses_recorded_workspace(ledger_client, tmp_path):
    from types import SimpleNamespace

    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    root, config, session, record = ledger_client
    project = tmp_path / "TEST-protected-project"
    project.mkdir()
    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row.get("type") == "session_meta":
            row["payload"]["cwd"] = str(project)
        elif config.host != "codex":
            row["cwd"] = str(project)
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    clock = SimpleNamespace(utc_now=lambda: "2026-09-24T19:59:00Z", monotonic=time.monotonic)
    core = MemoryCore(CoreConfig(config.to_binding()), clock=clock)
    context = trusted_context(
        config, resolve_runtime_audience(config, str(project)), session_id=session, project_root=str(project)
    )
    owner = MemoryManagement(core, InstallationMaintenance(context))
    owner.private_on(target="project", project=str(project))
    clock.utc_now = lambda: "2026-09-24T20:01:00Z"
    owner.private_off(target="project", project=str(project))
    reconcile_store(config.to_binding(), seconds=10)
    assert not _sources(root)


def test_codex_context_only_page_keeps_workspace_for_later_messages(ledger_client, tmp_path):
    from types import SimpleNamespace

    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    root, config, session, record = ledger_client
    if config.host != "codex":
        pytest.skip("context records belong to the Codex format")
    protected = tmp_path / "TEST-resumed-project"
    protected.mkdir()
    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    rows.insert(1, dict(type="turn_context", timestamp=NOW, payload=dict(cwd=str(protected))))
    encoded = [(json.dumps(row) + "\n").encode() for row in rows]
    record.write_bytes(b"".join(encoded))
    page = transcript.read(record, 0, limit=sum(map(len, encoded[:2])), rows=transcript.codex_said)
    assert all(entry is None for _end, entry in page)
    through = page[-1][0]
    cursor = transcript.Cursor(config.home, session, record)
    cursor.save(through, directory=page.directory_at(through))
    assert cursor.directory() is not None
    clock = SimpleNamespace(utc_now=lambda: "2026-09-24T19:59:00Z", monotonic=time.monotonic)
    core = MemoryCore(CoreConfig(config.to_binding()), clock=clock)
    context = trusted_context(
        config, resolve_runtime_audience(config, str(protected)), session_id=session, project_root=str(protected)
    )
    owner = MemoryManagement(core, InstallationMaintenance(context))
    owner.private_on(target="project", project=str(protected))
    clock.utc_now = lambda: "2026-09-24T20:01:00Z"
    owner.private_off(target="project", project=str(protected))
    reconcile_store(config.to_binding(), seconds=10)
    assert not _sources(root)


def test_unknown_record_workspace_cannot_bypass_project_private_history(ledger_client, tmp_path):
    from types import SimpleNamespace

    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    root, config, session, record = ledger_client
    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("cwd", None)
        if row.get("type") == "session_meta":
            row["payload"].pop("cwd", None)
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    protected = tmp_path / "TEST-private-unknown-origin"
    protected.mkdir()
    clock = SimpleNamespace(utc_now=lambda: "2026-09-24T19:59:00Z", monotonic=time.monotonic)
    core = MemoryCore(CoreConfig(config.to_binding()), clock=clock)
    context = trusted_context(
        config, resolve_runtime_audience(config, str(protected)), session_id=session, project_root=str(protected)
    )
    owner = MemoryManagement(core, InstallationMaintenance(context))
    owner.private_on(target="project", project=str(protected))
    clock.utc_now = lambda: "2026-09-24T20:01:00Z"
    owner.private_off(target="project", project=str(protected))
    reconcile_store(config.to_binding(), seconds=10)
    assert not _sources(root)


def test_unrecognized_metadata_kind_does_not_stop_a_rollout_page(tmp_path):
    from scope_recall.adapters.clients.transcript import codex_said, read

    record = tmp_path / "TEST-malformed-envelope.jsonl"
    rows = [
        dict(type="session_meta", payload=dict(id="TEST-meta", cwd=str(tmp_path))),
        dict(type=[], payload={}),
        dict(
            type="response_item",
            timestamp=NOW,
            payload=dict(
                type="message",
                role="user",
                content=[dict(type="input_text", text="TEST retained message")],
            ),
        ),
    ]
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    page = read(record, 0, rows=codex_said)
    assert [entry.text for _end, entry in page if entry is not None] == ["TEST retained message"]


@pytest.mark.parametrize("state", ["paused", "read-only"])
def test_explicit_replay_rechecks_entry_state(ledger_client, tmp_path, capsys, state):
    """A state change after preview still prevents the selected capture."""
    from scope_recall.contracts import TrustedContext
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance
    from scope_recall.maintenance.cli import main

    root, config, _session, record = ledger_client
    records = tmp_path / ("sessions" if config.host == "codex" else "projects")
    target = records / record.relative_to(config.home / records.name)
    target.parent.mkdir(parents=True)
    target.write_bytes(record.read_bytes())
    args = [
        "replay-sessions",
        "--host",
        config.host,
        "--instance-root",
        str(config.home),
        "--records",
        str(records),
        "--since",
        NOW,
        "--json",
    ]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    with closing(CodexHookHandler(config)) as hook:
        binding = config.to_binding()
        owner = MemoryManagement(
            hook.core,
            InstallationMaintenance(TrustedContext(binding, "TEST-owner", binding.scope_ids, "host_generated")),
        )
        owner.set_entry_state(config.entry_id, state, actor="TEST-owner")
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 0
    assert not _sources(root)
    assert main(args) == 0
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["events"] == 0
    assert blocked["rejected"][f"entry_state:{state}"] == 2


def test_explicit_replay_refuses_registered_entry_and_store_directories(store, tmp_path, capsys):
    """Declaring a host directory cannot select a registered entry or the store."""
    from scope_recall.maintenance.cli import main

    root, homes, home, _scope = store
    for parent in (home, homes["agent3"], root):
        records = parent / "projects"
        records.mkdir(exist_ok=True)
        args = [
            "replay-sessions",
            "--host",
            "claude-code",
            "--instance-root",
            str(home),
            "--records",
            str(records),
            "--since",
            NOW,
            "--json",
        ]
        assert main(args) != 0
        assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_explicit_replay_local_codex_time_window(installed, tmp_path, capsys):
    """Local authorization and recorded working directories bind each selected rollout."""
    from scope_recall.maintenance.cli import main

    config, _core, _clock, project = installed
    records = tmp_path / "TEST-native" / "sessions"
    record = records / "2026/09/24/rollout-TEST-window.jsonl"
    record.parent.mkdir(parents=True)
    rows = [dict(type="session_meta", timestamp=NOW, payload=dict(id="TEST-window", cwd=str(project)))]
    for minute in (0, 1, 2):
        rows.append(
            dict(
                type="response_item",
                timestamp=f"2026-09-24T20:0{minute}:00Z",
                payload=dict(
                    type="message", role="user", content=[dict(type="input_text", text=f"TEST window {minute}")]
                ),
            )
        )
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    args = [
        "replay-sessions",
        "--host",
        "codex",
        "--instance-root",
        str(config.config_path.parent),
        "--records",
        str(records),
        "--since",
        "2026-09-24T20:01:00Z",
        "--until",
        "2026-09-24T20:02:00Z",
        "--json",
    ]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["events"] == 2
    from scope_recall.core.private import normalize_project_path

    assert preview["session_details"][0]["cwd"] == [normalize_project_path(str(project))]
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 2
    with closing(sqlite3.connect(config.data_directory / "memory.sqlite3")) as db:
        assert {row[0] for row in db.execute("SELECT content FROM source_events")} == {"TEST window 1", "TEST window 2"}


def test_explicit_replay_continues_after_a_bounded_capture_page(store, tmp_path, capsys, monkeypatch):
    """A long replay resumes its in-memory offset without advancing the ordinary cursor."""
    from scope_recall.adapters.clients import record_reader
    from scope_recall.maintenance.cli import main

    root, _homes, home, _scope = store
    records = tmp_path / "TEST-native" / "projects"
    record = records / "TEST-project" / "TEST-multipage.jsonl"
    record.parent.mkdir(parents=True)
    rows = [
        dict(
            type="user",
            uuid=f"TEST-{i}",
            timestamp=NOW,
            origin=dict(kind="human"),
            message=dict(role="user", content=f"TEST item {i}"),
        )
        for i in range(4)
    ]
    record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    args = [
        "replay-sessions",
        "--host",
        "claude-code",
        "--instance-root",
        str(home),
        "--records",
        str(records),
        "--since",
        NOW,
        "--json",
    ]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    real_capture = CodexHookHandler.capture
    real_read = record_reader.RecordReader.read
    calls = []

    def slow_capture(self, *args, **kwargs):
        result = real_capture(self, *args, **kwargs)
        time.sleep(0.2)
        return result

    def counted_read(self, *args, **kwargs):
        calls.append(1)
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(record_reader, "_RECORD_READ_S", 0.8)
    monkeypatch.setattr(CodexHookHandler, "capture", slow_capture)
    monkeypatch.setattr(record_reader.RecordReader, "read", counted_read)
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert json.loads(capsys.readouterr().out)["written"] == 4
    assert len(calls) > 1
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM source_events WHERE entry_id='claude-code'").fetchone()[0] == 4


def _codex_turn_user_row(
    text: str,
    turn: str,
    *,
    message_id: str = "m1",
    sequence: int = 1,
    order: int = 7,
    mcp_attribution: object = "DEFAULT_NONE",
    complete: bool = True,
    client_authored: bool = False,
) -> dict:
    meta: dict = dict(
        history_sequence=sequence,
        sampled_through_sequence=max(0, sequence - 1),
        user_input_order=order,
        client_authored=client_authored,
        retained_source=dict(
            complete=complete,
            revision="r-" + message_id,
            id=dict(message_id=message_id, turn_id=turn, role="user"),
        ),
    )
    if mcp_attribution == "DEFAULT_NONE":
        meta["mcp_attribution"] = dict(status="none")
    elif mcp_attribution is not None:
        meta["mcp_attribution"] = mcp_attribution
    return dict(
        timestamp="2026-06-01T00:00:00+00:00",
        type="response_item",
        payload=dict(
            type="message",
            role="user",
            id=message_id,
            content=[dict(type="input_text", text=text)],
            internal_chat_message_metadata_passthrough=dict(
                turn_id=turn,
                content_item_kinds=["user.text"],
                content_item_metadata=[dict(provenance=dict(type="user"))],
            ),
        ),
        metadata=meta,
    )


@pytest.mark.parametrize("kind", ["full", "missing_mcp_attr", "complete_mcp_attr", "incomplete_retained", "large"])
@pytest.mark.parametrize("first", ["hook", "replay"])
def test_codex_replay_and_prompt_hook_idempotent_across_order_and_large_rollout(tmp_path, monkeypatch, kind, first):
    """Capture idempotency holds regardless of hook/replay order, missing attribution, old timestamps or >READ_BYTES."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.maintenance import shared

    root, home = tmp_path / "store", tmp_path / "home"
    shared.init_shared(root=root, agent_id="test")
    shared.attach(
        root=root,
        instance_root=home,
        host="codex",
        entry_id="codex",
        display_name="Test",
        now="2026-01-01T00:00:00Z",
    )
    cfg = load_shared_client(home, "codex")
    path = home / "sessions/2026/10/01/rollout-test.jsonl"
    path.parent.mkdir(parents=True)
    text, turn, session = "TEST blue valve", "test-turn", "test-session"
    mcp_attr: object = "DEFAULT_NONE"
    complete = True
    if kind == "missing_mcp_attr":
        mcp_attr = None
    elif kind == "complete_mcp_attr":
        mcp_attr = dict(status="complete", sources=[dict(server_name="demo", tool_name="t")])
    elif kind == "incomplete_retained":
        mcp_attr = None
        complete = False
    row = _codex_turn_user_row(text, turn, mcp_attribution=mcp_attr, complete=complete)
    meta_row = dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path), source="cli"))
    with path.open("w", encoding="utf-8") as handle:
        print(json.dumps(meta_row), file=handle)
        if kind == "large":
            monkeypatch.setattr(transcript, "READ_BYTES", 8192)
            for _ in range(10):
                print(json.dumps(dict(type="ignored", payload="x" * 2048)), file=handle)
        print(json.dumps(row), file=handle)
    monkeypatch.setattr(CodexHookHandler, "launch_worker", lambda self, *a, **k: None)

    def replay():
        for _ in range(5):
            reconcile_store(cfg.to_binding(), seconds=5)

    def prompt():
        with closing(CodexHookHandler(cfg)) as hook:
            hook.handle_payload(
                dict(
                    hook_event_name="UserPromptSubmit",
                    session_id=session,
                    turn_id=turn,
                    prompt=text,
                    cwd=str(tmp_path),
                    transcript_path=str(path),
                )
            )
            hook.finish_prompt_capture()

    for step in [prompt, replay] if first == "hook" else [replay, prompt]:
        step()
    replay()
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        counts = db.execute(
            "SELECT count(*), count(DISTINCT source_event_key) FROM source_events WHERE role='user' AND content=?",
            (text,),
        ).fetchone()
    assert counts == (1, 1)


def test_codex_large_rollout_preserves_identical_opener_and_steer_and_deleted_opener_suppression(tmp_path, monkeypatch):
    """Bounded pages preserve identical opener + steer in one turn and never resurrect a deleted opener."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance
    from scope_recall.maintenance import shared

    root, home = tmp_path / "store", tmp_path / "home"
    shared.init_shared(root=root, agent_id="test")
    shared.attach(
        root=root,
        instance_root=home,
        host="codex",
        entry_id="codex",
        display_name="Test",
        now="2026-01-01T00:00:00Z",
    )
    cfg = load_shared_client(home, "codex")
    path = home / "sessions/2026/10/01/rollout-steer.jsonl"
    path.parent.mkdir(parents=True)
    text, turn, session = "TEST repeat identical", "turn-dup", "sess-dup"
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    meta_row = dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path), source="cli"))
    opener_row = _codex_turn_user_row(text, turn, message_id="m1", sequence=1, order=7, mcp_attribution=None)
    steer_row = _codex_turn_user_row(text, turn, message_id="m2", sequence=2, order=8, mcp_attribution=None)
    with path.open("w", encoding="utf-8") as handle:
        print(json.dumps(meta_row), file=handle)
        print(json.dumps(opener_row), file=handle)
        for _ in range(10):
            print(json.dumps(dict(type="ignored", payload="x" * 2048)), file=handle)
        print(json.dumps(steer_row), file=handle)
    monkeypatch.setattr(CodexHookHandler, "launch_worker", lambda self, *a, **k: None)
    for _ in range(6):
        reconcile_store(cfg.to_binding(), seconds=5)
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = db.execute(
            "SELECT event_id, source_event_key FROM source_events WHERE role='user' AND content=? ORDER BY rowid",
            (text,),
        ).fetchall()
    assert len(rows) == 2
    assert any(":user:turn-dup@1" in key for _ref, key in rows)
    assert any(":record:m2@1" in key for _ref, key in rows)
    # Delete the opener, drop the cursor, and replay from byte 0: opener stays suppressed, steer stays visible.
    opener_ref = next(ref for ref, key in rows if ":user:turn-dup@1" in key)
    steer_ref = next(ref for ref, key in rows if ":record:m2@1" in key)
    core = MemoryCore(CoreConfig(cfg.to_binding()))
    ctx = trusted_context(cfg, resolve_runtime_audience(cfg, str(home)), session_id=session)
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.apply(owner.preview([opener_ref]))
    assert [item["ref"] for item in owner.list()["items"]] == [steer_ref]
    transcript.Cursor(home, session, path).path.unlink(missing_ok=True)
    for _ in range(6):
        reconcile_store(cfg.to_binding(), seconds=5)
    assert [item["ref"] for item in owner.list()["items"]] == [steer_ref]
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        total = db.execute("SELECT count(*) FROM source_events WHERE role='user'").fetchone()[0]
    assert total == 2


def test_codex_incomplete_first_boundary_across_pages_prevents_steer_claiming_turn_key(tmp_path, monkeypatch):
    """An incomplete opener on page 1 stops a valid steer on page 2 from claiming user:<turn_id>."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.maintenance import shared

    root, home = tmp_path / "store", tmp_path / "home"
    shared.init_shared(root=root, agent_id="test")
    shared.attach(
        root=root,
        instance_root=home,
        host="codex",
        entry_id="codex",
        display_name="Test",
        now="2026-01-01T00:00:00Z",
    )
    cfg = load_shared_client(home, "codex")
    path = home / "sessions/2026/10/01/rollout-incomplete.jsonl"
    path.parent.mkdir(parents=True)
    turn, session = "turn-inc", "sess-inc"
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    meta_row = dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path), source="cli"))
    bad_first = _codex_turn_user_row(
        "TEST client authored", turn, message_id="m1", sequence=1, order=0, client_authored=True
    )
    steer = _codex_turn_user_row("TEST real steer", turn, message_id="m2", sequence=2, order=1, mcp_attribution=None)
    with path.open("w", encoding="utf-8") as handle:
        print(json.dumps(meta_row), file=handle)
        print(json.dumps(bad_first), file=handle)
        for _ in range(10):
            print(json.dumps(dict(type="ignored", payload="x" * 2048)), file=handle)
        print(json.dumps(steer), file=handle)
    monkeypatch.setattr(CodexHookHandler, "launch_worker", lambda self, *a, **k: None)
    for _ in range(6):
        reconcile_store(cfg.to_binding(), seconds=5)
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = db.execute(
            "SELECT source_event_key FROM source_events WHERE role='user' AND content='TEST real steer'"
        ).fetchall()
    keys = [row[0] for row in rows]
    assert len(keys) == 1 and ":record:m2@1" in keys[0]


def test_codex_separate_home_sessions_root_reconciles_and_replay_sessions_dedups_large_rollout(
    tmp_path, monkeypatch, capsys
):
    """Declared --sessions-root enables ledger replay and replay-sessions dedups >READ_BYTES Codex openers."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.maintenance import shared
    from scope_recall.maintenance.cli import main

    root, home, host_home = tmp_path / "store", tmp_path / "entry", tmp_path / "host"
    sessions = host_home / "sessions"
    shared.init_shared(root=root, agent_id="test")
    assert (
        shared.main(
            [
                "attach",
                "--host",
                "codex",
                "--instance-root",
                str(home),
                "--root",
                str(root),
                "--entry",
                "codex",
                "--display-name",
                "Test",
                "--sessions-root",
                str(sessions),
            ]
        )
        == 0
    )
    attached_out = json.loads(capsys.readouterr().out)
    assert attached_out["sessions_root"] == str(sessions.resolve())
    cfg = load_shared_client(home, "codex")
    path = sessions / "2026/10/01/rollout-sep.jsonl"
    path.parent.mkdir(parents=True)
    text, turn, session = "TEST separate root opener", "turn-sep", "sess-sep"
    monkeypatch.setattr(transcript, "READ_BYTES", 8192)
    meta_row = dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path), source="cli"))
    opener_row = _codex_turn_user_row(text, turn, message_id="m1", sequence=1, order=0, mcp_attribution=None)
    opener_row["timestamp"] = (datetime.now(UTC) + timedelta(seconds=5)).isoformat()
    with path.open("w", encoding="utf-8") as handle:
        print(json.dumps(meta_row), file=handle)
        for _ in range(10):
            print(json.dumps(dict(type="ignored", payload="x" * 2048)), file=handle)
        print(json.dumps(opener_row), file=handle)
    monkeypatch.setattr(CodexHookHandler, "launch_worker", lambda self, *a, **k: None)
    for _ in range(6):
        reconcile_store(cfg.to_binding(), seconds=5)
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = db.execute(
            "SELECT source_event_key FROM source_events WHERE role='user' AND content=?", (text,)
        ).fetchall()
    keys = [row[0] for row in rows]
    assert len(keys) == 1 and ":user:turn-sep@1" in keys[0]
    # replay-sessions preview on the same large rollout sees it as duplicate, not new.
    args = [
        "replay-sessions",
        "--host",
        "codex",
        "--instance-root",
        str(home),
        "--records",
        str(sessions),
        "--since",
        "2026-01-01T00:00:00Z",
        "--json",
    ]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["events"] == 0 and preview["rejected"].get("duplicate") == 1


def test_codex_legacy_cursor_without_openers_tracked_and_oversize_opener_preserve_steer(tmp_path, monkeypatch):
    """Legacy pre-upgrade cursors rebuild openers from byte 0, and oversize (>line cap) openers block steer theft."""
    from scope_recall.adapters.clients import transcript
    from scope_recall.maintenance import shared

    root, home = tmp_path / "store", tmp_path / "home"
    shared.init_shared(root=root, agent_id="test")
    shared.attach(
        root=root,
        instance_root=home,
        host="codex",
        entry_id="codex",
        display_name="Test",
        now="2026-01-01T00:00:00Z",
    )
    cfg = load_shared_client(home, "codex")
    path = home / "sessions/2026/10/01/rollout-oversize.jsonl"
    path.parent.mkdir(parents=True)
    turn, session = "turn-oversize", "sess-oversize"
    meta_row = dict(type="session_meta", payload=dict(id=session, cwd=str(tmp_path), source="cli"))
    big_opener = _codex_turn_user_row("TEST " + ("a" * 2048), turn, message_id="m1", sequence=1, order=0)
    steer = _codex_turn_user_row(
        "TEST follow-up steer", turn, message_id="m2", sequence=2, order=1, mcp_attribution=None
    )
    line_meta = (json.dumps(meta_row) + "\n").encode("utf-8")
    line_big = (json.dumps(big_opener) + "\n").encode("utf-8")
    line_steer = (json.dumps(steer) + "\n").encode("utf-8")
    path.write_bytes(line_meta + line_big + line_steer)

    # 1. Pre-upgrade legacy cursor (offset > 0, no openers_tracked flag) resets cleanly to 0 on snapshot.
    cursor = transcript.Cursor(home, session, path)
    cursor.save(len(line_meta) + len(line_big), directory=str(tmp_path))
    assert cursor.snapshot(require_openers_tracked=True)[0] == 0

    # 2. Oversize first user line (> _MAX_JSONL_LINE_BYTES) still records incomplete opener placeholder,
    #    so the later steer stays record:m2 and never steals user:<turn>.
    monkeypatch.setattr(transcript, "_MAX_JSONL_LINE_BYTES", 1024)
    monkeypatch.setattr(CodexHookHandler, "launch_worker", lambda self, *a, **k: None)
    reconcile_store(cfg.to_binding(), seconds=5)
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = db.execute(
            "SELECT source_event_key FROM source_events WHERE role='user' AND content='TEST follow-up steer'"
        ).fetchall()
    assert len(rows) == 1 and ":record:m2@1" in rows[0][0]
