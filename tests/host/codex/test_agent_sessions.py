"""Sessions Codex opens for its own agents, such as the reviewer of an approval request: no entry stores them."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest
from scope_recall.adapters.clients import remote_client, transcript
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.clients.ledger import reconcile_store
from scope_recall.maintenance.cli import main

from tests.host.codex.test_remote import _client, _free_port, _hook
from tests.host.codex.test_shared_client import NOW, _codex_client, store

PERSON, AGENT = "TEST-person-session", "TEST-agent-session"
AGENT_SOURCES = [
    {"subagent": {"other": "guardian"}},
    {"subagent": "review"},
    {"subagent": {"thread_spawn": {"parent_thread_id": PERSON, "depth": 1}}},
]


def _record(sessions, session, source, cwd, *, prompt="TEST words", reply="TEST answer", at=NOW, **meta):
    """One rollout as Codex writes it: its metadata first, then the messages."""
    payload = dict(id=session, cwd=str(cwd), source=source, **meta)
    rows = [dict(type="session_meta", timestamp=at, payload=payload)]
    for role, kind, text in (("user", "input_text", prompt), ("assistant", "output_text", reply)):
        message = dict(type="message", role=role, content=[dict(type=kind, text=text)])
        rows.append(dict(type="response_item", timestamp=at, payload=message))
    path = sessions / "2026/10/01" / f"rollout-TEST-{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _turn(session, record, cwd, *, prompt="TEST words", reply="TEST answer"):
    shared = dict(session_id=session, turn_id="TEST-turn", cwd=str(cwd), transcript_path=str(record))
    return (
        dict(shared, hook_event_name="UserPromptSubmit", prompt=prompt),
        dict(shared, hook_event_name="Stop", last_assistant_message=reply),
    )


def _stored(root):
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        return db.execute(
            "SELECT role,origin,content FROM source_events WHERE entry_id='codex' ORDER BY rowid"
        ).fetchall()


@pytest.fixture
def codex(store, tmp_path):
    root = store[0]
    return root, load_shared_client(_codex_client(root, tmp_path), "codex")


@pytest.mark.parametrize("source", AGENT_SOURCES)
@pytest.mark.parametrize("named", [AGENT, PERSON])
def test_hooks_of_an_agent_s_session_store_nothing(codex, tmp_path, source, named):
    """The rollout decides, whether the hook names the agent's own session or the conversation it works for."""
    root, config = codex
    record = _record(config.home / "sessions", AGENT, source, tmp_path, session_id=PERSON, parent_thread_id=PERSON)
    with closing(CodexHookHandler(config)) as hook:
        for payload in _turn(named, record, tmp_path):
            assert hook.handle_payload(payload) == {}
            assert hook.diagnostics.last_reason == "agent_run"
    assert _stored(root) == []


@pytest.mark.parametrize("source", ["vscode", "exec", "cli", None, {"custom": "TEST-program"}])
def test_hooks_of_a_person_s_session_are_stored(codex, tmp_path, source):
    root, config = codex
    prompt = "TEST The following is the Codex agent history whose request action you are assessing."
    # A hook's message and its record line are one message when their words and moment agree.
    now = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    record = _record(config.home / "sessions", PERSON, source, tmp_path, prompt=prompt, at=now, session_id=PERSON)
    with closing(CodexHookHandler(config)) as hook:
        for payload in _turn(PERSON, record, tmp_path, prompt=prompt):
            hook.handle_payload(payload)
    assert _stored(root) == [("user", "human_direct", prompt), ("assistant", "assistant_visible", "TEST answer")]


def test_recovery_from_records_passes_over_an_agent_s_session(codex, tmp_path):
    root, config = codex
    _record(config.home / "sessions", AGENT, AGENT_SOURCES[0], tmp_path, prompt="TEST reviewed request")
    _record(config.home / "sessions", PERSON, "vscode", tmp_path, prompt="TEST own request")
    reconcile_store(config.to_binding(), seconds=10)
    assert [row[2] for row in _stored(root)] == ["TEST own request", "TEST answer"]


def test_replay_reports_an_agent_s_session_and_imports_only_the_person_s(codex, tmp_path, capsys):
    root, config = codex
    records = tmp_path / "TEST-external" / "sessions"
    _record(records, AGENT, AGENT_SOURCES[0], tmp_path, prompt="TEST reviewed request")
    _record(records, PERSON, "vscode", tmp_path, prompt="TEST own request")
    args = ["replay-sessions", "--host", "codex", "--instance-root", str(config.home)]
    args += ["--records", str(records), "--since", NOW, "--json"]
    assert main(args) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["sessions"], preview["events"], preview["rejected"]) == (1, 2, {"agent_run": 1})
    assert main([*args, "--yes", "--preview-id", preview["preview_id"]]) == 0
    assert [row[2] for row in _stored(root)] == ["TEST own request", "TEST answer"]


def test_a_remote_client_keeps_an_agent_s_session_on_its_machine(tmp_path, monkeypatch):
    """Only the client can read the record, so nothing of the session is sent or left in the spool."""
    client = _client(tmp_path, "codex", _free_port())
    sent = []
    monkeypatch.setattr(remote_client, "_post", lambda config, body, timeout: sent.append(body) or {})
    monkeypatch.setattr(
        remote_client, "_private_check", lambda *args: dict(mode="none", capture_blocked=False, recall_blocked=False)
    )
    agent = _record(tmp_path / "sessions", AGENT, AGENT_SOURCES[0], tmp_path)
    for payload in _turn(AGENT, agent, tmp_path):
        assert _hook(client, payload) == {}
    assert sent == [] and not list(remote_client._spool_dir(client).glob("*"))
    person = _record(tmp_path / "sessions", PERSON, "vscode", tmp_path)
    for payload in _turn(PERSON, person, tmp_path):
        _hook(client, payload)
    assert [body["payload"]["hook_event_name"] for body in sent] == ["UserPromptSubmit", "Stop"]


def test_a_server_does_not_open_the_record_a_remote_request_names(codex, tmp_path, monkeypatch):
    root, config = codex
    record = _record(tmp_path / "elsewhere", AGENT, AGENT_SOURCES[0], tmp_path)
    opened = []
    monkeypatch.setattr(transcript, "codex_agent_session", lambda value: opened.append(value) or True)
    prompt, _stop = _turn(PERSON, record, tmp_path)
    with closing(CodexHookHandler(config)) as hook:
        hook.handle_payload(prompt, local_record=False)
    assert opened == [] and [row[2] for row in _stored(root)] == ["TEST words"]
