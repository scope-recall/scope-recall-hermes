"""Regression coverage for Hermes hook capture bounds, partial recall under deadline, and resident recall."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from scope_recall.adapters.clients import local_endpoint, resident_entry, store_service
from scope_recall.adapters.hermes import ScopeRecallHermesAdapter
from scope_recall.adapters.hermes import hooks as hermes_hooks
from scope_recall.adapters.hermes.installation import build_installation_manifest, install_hermes_scope_recall
from scope_recall.adapters.hermes.shared_entries import attach_shared_entry, new_shared_payload, write_shared_payload
from scope_recall.contracts import validate_payload
from scope_recall.core import CoreConfig, MemoryCore, retrieval_storage
from scope_recall.maintenance import resident as resident_cli

from tests.v11_support import source_event


def test_pre_api_request_hook_stops_within_deadline_instead_of_overrunning_host_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When lock contention slows steer processing, pre_api_request stops inside the host timeout."""
    home = tmp_path / "TEST-hermes-home"
    install_hermes_scope_recall(home, agent_id="TEST-agent")
    provider = ScopeRecallHermesAdapter()
    provider.initialize(
        "TEST-session",
        hermes_home=str(home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )

    class FakePluginContext:
        def __init__(self) -> None:
            self.callbacks: dict[str, object] = {}

        def register_hook(self, event: str, callback: object) -> None:
            self.callbacks[event] = callback

    ctx = FakePluginContext()
    monkeypatch.setattr(hermes_hooks, "_iter_hook_callbacks", lambda: lambda *args: ())
    hermes_hooks.register_capture_hooks(ctx, provider)
    callback = ctx.callbacks["pre_api_request"]
    assert callable(callback)

    monkeypatch.setattr(hermes_hooks, "host_hook_timeout", lambda: 0.9)
    provider.on_turn_start(1, "TEST opener under contention", session_id="TEST-session")

    original_pre_api = provider._turns.pre_api
    release_contender = threading.Event()
    contender_held = threading.Event()

    def contender() -> None:
        with provider._lock:
            contender_held.set()
            release_contender.wait(timeout=2.0)

    def pre_api_then_contend(**kwargs):
        result = original_pre_api(**kwargs)

        # Immediately after pre_api releases _lock, another session callback holds _lock for 1.5s,
        # reproducing unbounded blocking inside steers() past the host's 0.9s hook timeout.
        def grab_after_release() -> None:
            time.sleep(0.01)
            contender()

        threading.Thread(target=grab_after_release, daemon=True).start()
        time.sleep(0.05)
        return result

    monkeypatch.setattr(provider._turns, "pre_api", pre_api_then_contend)

    history = [
        {
            "role": "user",
            "display_kind": "steer",
            "content": f"TEST steer message {idx}",
            "timestamp": f"2026-10-10T10:00:{idx:02d}Z",
        }
        for idx in range(1, 10)
    ]

    caplog.set_level(logging.WARNING, logger="scope_recall")
    try:
        started = time.monotonic()
        callback(
            session_id="TEST-session",
            turn_id="TEST-turn-1",
            user_message="TEST opener under contention",
            conversation_history=history,
            hermes_home=str(home),
        )
        elapsed = time.monotonic() - started
    finally:
        release_contender.set()
        provider.shutdown()

    assert elapsed < 0.9, f"hook callback took {elapsed:.2f}s, exceeding 0.9s host timeout"
    assert not [rec for rec in caplog.records if "past the host's" in rec.getMessage()]
    assert (provider._calls.counts().get("pre_api_request_overran") or 0) == 0


def test_recall_packet_delivers_collected_items_when_collection_hits_deadline(tmp_path: Path, monkeypatch) -> None:
    """Candidates collected before a deadline interruption still hydrate and ship within the release reserve."""
    home = tmp_path / "TEST-partial-home"
    binding, core = install_hermes_scope_recall(home, agent_id="TEST-agent")
    scope = next(iter(binding.scope_ids))
    from scope_recall.contracts import TrustedContext

    ctx = TrustedContext(binding, "TEST-partial-session", frozenset({scope}), "human_direct")
    for idx in range(4):
        core.record_event(
            ctx,
            source_event(
                content=f"TEST CobaltFalcon deployment port is 94{idx}0.", source_event_key=f"TEST-partial-{idx}"
            ),
            scope_id=scope,
            remaining_seconds=5.0,
        )

    original_claims = retrieval_storage.RetrievalStorage.claims

    def slow_claims(self, tx, context, *, limit):
        # Simulate GIL contention pushing wall time past working.deadline right after lexical succeeded,
        # while leaving part of the release reserve before search_context.deadline.
        clock._mono = context.deadline + 0.08
        return original_claims(self, tx, context, limit=limit)

    class FakeClock:
        def __init__(self) -> None:
            self._mono = 100.0

        def monotonic(self) -> float:
            return self._mono

        def utc_now(self) -> str:
            return "2026-10-10T10:05:00Z"

    clock = FakeClock()
    timed_core = MemoryCore(CoreConfig(binding), clock=clock)
    monkeypatch.setattr(retrieval_storage.RetrievalStorage, "claims", slow_claims)

    packet = timed_core.recall_packet(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": "TEST-partial-deadline",
            "query": "CobaltFalcon deployment port",
            "mode": "current",
            "max_items": 3,
            "budget_tokens": 2048,
        },
        deadline_seconds=0.5,
        background_without_evidence=False,
    )
    validate_payload("recall_packet", packet)
    assert "deadline_exceeded_collect" in packet["gaps"]
    assert len(packet["items"]) >= 1
    assert packet["status"] == "partial"
    assert any("CobaltFalcon" in item["content"] for item in packet["items"])


def _seed_shared_hermes_store(tmp_path: Path):
    """Create a synthetic shared store with owner_private and group-only scopes and seed one event in each."""
    from scope_recall.contracts import TrustedContext

    store_root = tmp_path / "TEST-shared-store"
    write_shared_payload(store_root, new_shared_payload(store_root, agent_id="TEST-agent", test_mode=True))
    hermes_home = tmp_path / "TEST-hermes-entry"
    hermes_home.mkdir()
    manifest = build_installation_manifest(
        hermes_home, agent_id="TEST-agent", agent_workspace="default", test_mode=True
    )
    shared_scope = "scope:TEST-group-shared"
    owner_scope = manifest.audience_scopes["owner_private"]
    updated_audiences = [
        {**row, "allowed_scope_ids": sorted({*row["allowed_scope_ids"], shared_scope})} for row in manifest.audiences
    ]
    group_row = {
        "platform": "telegram",
        "user_id": "TEST-visitor",
        "chat_type": "group",
        "chat_id": "TEST-group-1",
        "thread_id": "",
        "gateway_session_key": "",
        "agent_workspace": "default",
        "kind": "conversation",
        "allowed_scope_ids": [shared_scope],
        "writable_scope_ids": [shared_scope],
        "capture_scope_id": shared_scope,
    }
    manifest = type(manifest)(
        **{
            **manifest.__dict__,
            "scope_ids": frozenset({*manifest.scope_ids, shared_scope}),
            "audiences": (*updated_audiences, group_row),
        }
    )
    attached = attach_shared_entry(
        store_root,
        manifest,
        entry_id="desk",
        display_name="Desk Hermes",
        now="2026-10-10T10:00:00Z",
    )
    runtime_cfg = {
        "binding": {
            "agent_id": attached.agent_id,
            "installation_id": attached.installation_id,
            "data_directory": str(store_root),
            "scope_ids": sorted(attached.scope_ids),
            "test_mode": True,
            "installation_kind": "shared",
        },
        "session_id": "TEST-worker-session",
        "allowed_scope_ids": sorted(attached.scope_ids),
        "actor_origin": "human_direct",
        "owner_id": "TEST-owner",
        "request_seconds": 5.0,
        "drain_seconds": 5.0,
        "max_items": 4,
        "lease_seconds": 10.0,
        "gatekeeper": {"mode": "clue_only"},
        "auxiliary": {"external_embedding": False, "external_consolidation": False},
    }
    (hermes_home / "scope-recall" / "runtime-config.json").write_text(json.dumps(runtime_cfg), encoding="utf-8")
    seed_core = MemoryCore(CoreConfig(attached.to_binding()))
    seed_ctx = TrustedContext(attached.to_binding(), "TEST-seed", attached.scope_ids, "human_direct", entry_id="desk")
    seed_core.record_event(
        seed_ctx,
        source_event(content="TEST OrchidVault private passphrase policy is strict.", source_event_key="TEST-priv-1"),
        scope_id=owner_scope,
        remaining_seconds=5.0,
    )
    seed_core.record_event(
        seed_ctx,
        source_event(content="TEST OrchidVault public channel schedule is Tuesday.", source_event_key="TEST-shared-1"),
        scope_id=shared_scope,
        remaining_seconds=5.0,
    )
    return hermes_home, attached


def _exercise_resident_providers(hermes_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify owner and group sessions delegate prefetch and explicit recall while preserving scope isolation."""
    owner_provider = ScopeRecallHermesAdapter()
    owner_provider.initialize(
        "TEST-owner-cli",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )
    group_provider = ScopeRecallHermesAdapter()
    group_provider.initialize(
        "TEST-group-chat",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="telegram",
        user_id="TEST-visitor",
        chat_type="group",
        chat_id="TEST-group-1",
        thread_id="",
    )
    try:

        def forbidden_in_process(*args, **kwargs):
            raise AssertionError("TEST gateway should have used resident recall endpoint")

        monkeypatch.setattr(owner_provider._require_core(), "recall_packet", forbidden_in_process)
        monkeypatch.setattr(group_provider._require_core(), "recall_packet", forbidden_in_process)

        stop_hog = threading.Event()

        def gil_hog() -> None:
            acc = 0
            while not stop_hog.is_set():
                for i in range(100_000):
                    acc = (acc + i) ^ 0x5A5A
                time.sleep(0.002)
            assert acc >= 0

        hog = threading.Thread(target=gil_hog, daemon=True)
        hog.start()
        try:
            owner_provider.on_turn_start(1, "OrchidVault schedule policy", session_id="TEST-owner-cli")
            owner_text = owner_provider.prefetch(
                "What is the OrchidVault policy and schedule?", session_id="TEST-owner-cli"
            )
            group_provider.on_turn_start(1, "OrchidVault schedule policy", session_id="TEST-group-chat")
            group_text = group_provider.prefetch(
                "What is the OrchidVault policy and schedule?", session_id="TEST-group-chat"
            )
        finally:
            stop_hog.set()
            hog.join(timeout=2.0)

        assert "private passphrase policy" in owner_text
        assert "public channel schedule" in owner_text
        assert "public channel schedule" in group_text
        assert "private passphrase policy" not in group_text

        explicit = json.loads(
            owner_provider.handle_tool_call(
                "recall",
                {
                    "protocol_version": "1.1",
                    "query": "OrchidVault private passphrase policy",
                    "mode": "current",
                    "max_items": 4,
                    "budget_tokens": 2048,
                },
            )
        )
        assert any("private passphrase policy" in item["content"] for item in explicit["result"]["items"])
    finally:
        owner_provider.shutdown()
        group_provider.shutdown()


def test_hermes_resident_recall_serves_prefetch_and_preserves_scope_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Hermes delegates recall to an out-of-process resident endpoint while enforcing each session's audience."""
    os_home = tmp_path / "TEST-os-home"
    os_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USERPROFILE", str(os_home))
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: os_home))

    hermes_home, attached = _seed_shared_hermes_store(tmp_path)

    assert local_endpoint.resident_minutes(hermes_home, "hermes") == 120
    local_endpoint.request_recall(hermes_home, "hermes")
    assert local_endpoint.resident_alive(hermes_home, "hermes").is_file()
    assert store_service.library_minutes(attached.to_binding()) == 120

    resident_code = (
        "import sys\n"
        "from scope_recall.adapters.clients import resident_entry\n"
        "raise SystemExit(resident_entry.main(sys.argv[1:]))\n"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    resident_proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            resident_code,
            "--home",
            str(hermes_home),
            "--host",
            "hermes",
            "--idle-seconds",
            "60",
        ],
        creationflags=creationflags,
    )
    try:
        folder = local_endpoint.endpoints(hermes_home)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not list(folder.glob("*.json")):
            time.sleep(0.05)
        assert list(folder.glob("*.json")), "resident server did not advertise its endpoint"

        assert resident_cli.main(["status", "--home", str(hermes_home), "--host", "hermes"]) == 0
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["status"] == "ok"
        assert status_out["running"] is True
        assert status_out["resident_recall_minutes"] == 120

        _exercise_resident_providers(hermes_home, monkeypatch)

        assert resident_cli.main(["stop", "--home", str(hermes_home), "--host", "hermes"]) == 0
        stop_out = json.loads(capsys.readouterr().out)
        assert stop_out["running"] is False
    finally:
        if resident_proc.poll() is None:
            resident_proc.kill()
        resident_proc.wait(timeout=10)
    assert resident_entry is not None
    assert hermes_hooks._input_hook_deadline(100.0, 0.2) < 100.2


def test_hermes_resident_ignores_worker_only_config_and_cross_account_entries(tmp_path: Path) -> None:
    """Entries without their own runtime-config or pinned to another OS account stay at 0 resident minutes."""
    from scope_recall.adapters.clients.config import CodexConfigError
    from scope_recall.adapters.clients.hermes_resident import load_hermes_resident_target, shared_resident_entries
    from scope_recall.adapters.hermes.shared_entries import read_shared_payload

    store_root = tmp_path / "TEST-worker-only-store"
    write_shared_payload(store_root, new_shared_payload(store_root, agent_id="TEST-agent", test_mode=True))
    hermes_home = tmp_path / "TEST-lexical-entry"
    hermes_home.mkdir()
    manifest = build_installation_manifest(
        hermes_home, agent_id="TEST-agent", agent_workspace="default", test_mode=True
    )
    attached = attach_shared_entry(
        store_root, manifest, entry_id="lexical", display_name="Lexical Hermes", now="2026-10-10T10:00:00Z"
    )
    MemoryCore(CoreConfig(attached.to_binding())).initialize()
    (store_root / "runtime-config.json").write_text("{}", encoding="utf-8")

    # Worker's <store>/runtime-config.json alone does not enable resident recall on a lexical-only entry.
    assert local_endpoint.resident_minutes(hermes_home, "hermes") == 0

    # Pinning the entry to a different OS account excludes it from local resident target loading and enumeration.
    payload = read_shared_payload(store_root)
    payload["entries"][0]["local_account_id"] = "uid:999999999"
    write_shared_payload(store_root, payload)
    with pytest.raises(CodexConfigError, match="another local OS account"):
        load_hermes_resident_target(hermes_home)
    assert list(shared_resident_entries(attached.to_binding())) == []

    # A home holding both a shared-store attachment and its own installation.json is refused fail-closed.
    payload["entries"][0].pop("local_account_id", None)
    write_shared_payload(store_root, payload)
    (hermes_home / "scope-recall" / "installation.json").write_text("{}", encoding="utf-8")
    with pytest.raises(CodexConfigError, match="both its own installation and a shared store attachment"):
        load_hermes_resident_target(hermes_home)


def _seed_standalone_hermes_store(tmp_path: Path):
    """Create a standalone installation_kind=='local' Hermes home with owner_private and group scopes."""
    from scope_recall.adapters.hermes.installation import write_installation_manifest
    from scope_recall.contracts import TrustedContext

    hermes_home = tmp_path / "TEST-standalone-hermes"
    hermes_home.mkdir()
    shared_scope = "scope:TEST-local-group"
    manifest = build_installation_manifest(
        hermes_home, agent_id="TEST-agent", agent_workspace="default", test_mode=True
    )
    owner_scope = manifest.audience_scopes["owner_private"]
    updated_audiences = [
        {**row, "allowed_scope_ids": sorted({*row["allowed_scope_ids"], shared_scope})} for row in manifest.audiences
    ]
    group_row = {
        "platform": "telegram",
        "user_id": "TEST-visitor",
        "chat_type": "group",
        "chat_id": "TEST-group-1",
        "thread_id": "",
        "gateway_session_key": "",
        "agent_workspace": "default",
        "kind": "conversation",
        "allowed_scope_ids": [shared_scope],
        "writable_scope_ids": [shared_scope],
        "capture_scope_id": shared_scope,
    }
    manifest = type(manifest)(
        **{
            **manifest.__dict__,
            "scope_ids": frozenset({*manifest.scope_ids, shared_scope}),
            "audiences": (*updated_audiences, group_row),
        }
    )
    write_installation_manifest(manifest)
    seed_core = MemoryCore(CoreConfig(manifest.to_binding()))
    seed_core.initialize()
    seed_ctx = TrustedContext(manifest.to_binding(), "TEST-seed", manifest.scope_ids, "human_direct")
    seed_core.record_event(
        seed_ctx,
        source_event(content="TEST OrchidVault private passphrase policy is strict.", source_event_key="TEST-lpriv-1"),
        scope_id=owner_scope,
        remaining_seconds=5.0,
    )
    seed_core.record_event(
        seed_ctx,
        source_event(content="TEST OrchidVault public channel schedule is Tuesday.", source_event_key="TEST-lpub-1"),
        scope_id=shared_scope,
        remaining_seconds=5.0,
    )
    return hermes_home, manifest


def test_standalone_local_hermes_store_serves_resident_recall_outside_gateway_gil(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unattached installation_kind=='local' Hermes homes run resident recall and preserve audience isolation."""
    os_home = tmp_path / "TEST-local-os-home"
    os_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USERPROFILE", str(os_home))
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: os_home))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "TEST-venv"))

    hermes_home, manifest = _seed_standalone_hermes_store(tmp_path)

    # Without runtime-config.json, standalone local Hermes stays at 0 minutes and starts no resident process.
    assert manifest.installation_kind == "local"
    assert local_endpoint.resident_minutes(hermes_home, "hermes") == 0
    assert store_service.manage(manifest.to_binding()) == "disabled"

    runtime_cfg = {
        "binding": {
            "agent_id": manifest.agent_id,
            "installation_id": manifest.installation_id,
            "data_directory": str(manifest.data_directory),
            "scope_ids": sorted(manifest.scope_ids),
            "test_mode": True,
            "installation_kind": "local",
        },
        "session_id": "TEST-local-worker",
        "allowed_scope_ids": sorted(manifest.scope_ids),
        "actor_origin": "human_direct",
        "owner_id": "TEST-owner",
        "request_seconds": 5.0,
        "drain_seconds": 5.0,
        "max_items": 4,
        "lease_seconds": 10.0,
        "gatekeeper": {"mode": "clue_only"},
        "auxiliary": {"external_embedding": False, "external_consolidation": False},
    }
    (manifest.data_directory / "runtime-config.json").write_text(json.dumps(runtime_cfg), encoding="utf-8")

    assert local_endpoint.resident_minutes(hermes_home, "hermes") == 120
    assert store_service.library_minutes(manifest.to_binding()) == 120
    assert store_service.manage(manifest.to_binding()) == "idle"

    started_commands: list[list[str]] = []
    monkeypatch.setattr(
        local_endpoint,
        "start_detached",
        lambda command, cwd, environment: (started_commands.append(command), True)[1],
    )
    probe_provider = ScopeRecallHermesAdapter()
    probe_provider.initialize(
        "TEST-init-mark",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )
    probe_provider.shutdown()
    assert local_endpoint.resident_alive(hermes_home, "hermes").is_file()
    assert store_service.manage(manifest.to_binding()) == "started"
    assert store_service.manage(manifest.to_binding()) == "recent"
    assert len(started_commands) == 1

    resident_code = (
        "import sys\n"
        "from scope_recall.adapters.clients import resident_entry\n"
        "raise SystemExit(resident_entry.main(sys.argv[1:]))\n"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    resident_proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-c",
            resident_code,
            "--home",
            str(hermes_home),
            "--host",
            "hermes",
            "--idle-seconds",
            "60",
        ],
        creationflags=creationflags,
    )
    try:
        folder = local_endpoint.endpoints(hermes_home)
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and not list(folder.glob("*.json")):
            time.sleep(0.05)
        assert list(folder.glob("*.json")), "standalone local resident server did not advertise its endpoint"

        assert resident_cli.main(["status", "--home", str(hermes_home), "--host", "hermes"]) == 0
        status_out = json.loads(capsys.readouterr().out)
        assert status_out["status"] == "ok"
        assert status_out["running"] is True
        assert status_out["resident_recall_minutes"] == 120

        _exercise_resident_providers(hermes_home, monkeypatch)

        assert resident_cli.main(["stop", "--home", str(hermes_home), "--host", "hermes"]) == 0
        stop_out = json.loads(capsys.readouterr().out)
        assert stop_out["running"] is False
    finally:
        if resident_proc.poll() is None:
            resident_proc.kill()
        resident_proc.wait(timeout=10)


def _write_resident_receipt(home: Path, *, installation_id: str, env_file: Path) -> None:
    from scope_recall.adapters.installation_receipt import RECEIPT_FILENAME, RECEIPT_SCHEMA, receipt_digest

    payload = {
        "schema_version": RECEIPT_SCHEMA,
        "installation_id": installation_id,
        "host": "hermes",
        "instance_root": str(home),
        "env_file": str(env_file),
    }
    payload["receipt_sha256"] = receipt_digest(payload)
    (home / RECEIPT_FILENAME).write_text(json.dumps(payload), encoding="utf-8")


def _resident_explicit_embedding_config(
    manifest, scope_id: str, *, credential_key: str = "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY"
) -> dict:
    embed_endpoint = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:batchEmbedContents"
    return {
        "binding": {
            "agent_id": manifest.agent_id,
            "installation_id": manifest.installation_id,
            "data_directory": str(manifest.data_directory),
            "scope_ids": sorted(manifest.scope_ids),
            "test_mode": manifest.test_mode,
            "installation_kind": getattr(manifest, "installation_kind", "local"),
        },
        "session_id": "TEST-resident-credentials",
        "allowed_scope_ids": [scope_id],
        "actor_origin": "human_direct",
        "owner_id": "TEST-worker",
        "request_seconds": 10.0,
        "drain_seconds": 30.0,
        "max_items": 16,
        "lease_seconds": 30.0,
        "auxiliary": {
            "external_embedding": True,
            "external_consolidation": False,
            "installation_dir": str(manifest.data_directory),
            "budget": {
                "batch": "memory",
                "approved_models": ["gemini-embedding-2"],
                "pricing": {"gemini-embedding-2": {"input_usd_per_million": "0", "output_usd_per_million": "0"}},
                "cap_micro_usd": 0,
                "total_call_cap": 100,
                "total_input_cap": 100000,
                "total_output_cap": 0,
            },
            "embedding": {
                "model": "gemini-embedding-2",
                "endpoint": embed_endpoint,
                "dimensions": 3072,
                "dialect": "gemini",
                "credential_env": credential_key,
            },
        },
    }


def test_hermes_resident_handler_reads_explicit_credential_file_without_host_secret_scope(tmp_path, monkeypatch):
    """A resident resolves declared keys from its verified receipt's explicit credential file, not a host scope."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler

    hermes_home = tmp_path / "TEST-hermes-explicit-credentials"
    manifest, _core = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="local",
        agent_workspace="hermes",
        test_mode=False,
    )
    scope_id = next(iter(manifest.scope_ids))
    credential_file = tmp_path / "TEST-hermes-explicit-credentials.env"
    credential_file.write_text(
        "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-from-explicit-credential-file\n", encoding="utf-8"
    )
    (manifest.data_directory / "runtime-config.json").write_text(
        json.dumps(_resident_explicit_embedding_config(manifest, scope_id)), encoding="utf-8"
    )
    (hermes_home / ".env").write_text(
        "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-from-poisoned-dotenv\n", encoding="utf-8"
    )
    _write_resident_receipt(hermes_home, installation_id=manifest.installation_id, env_file=credential_file)
    monkeypatch.delenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )

    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        assert handler.runtime_ready
        assert handler._host_runtime._host_adapter == "hermes"
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") == "TEST-from-explicit-credential-file"
        credential_file.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-rotated\n", encoding="utf-8")
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") == "TEST-rotated"
        config_path = manifest.data_directory / "runtime-config.json"
        foreign_config = _resident_explicit_embedding_config(manifest, scope_id)
        foreign_config["binding"]["installation_id"] = "foreign-installation"
        config_path.write_text(json.dumps(foreign_config), encoding="utf-8")
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
        config_path.write_text(json.dumps(_resident_explicit_embedding_config(manifest, scope_id)), encoding="utf-8")
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") == "TEST-rotated"
        _write_resident_receipt(
            hermes_home,
            installation_id="revoked-installation",
            env_file=credential_file,
        )
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
        credential_file.write_text("", encoding="utf-8")
        monkeypatch.setenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", "TEST-ambient")
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
    finally:
        handler.close()


def _open_observer(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[str]:
    import builtins
    import io

    opened: list[str] = []
    target = os.path.normcase(os.path.abspath(os.fspath(path)))
    real_open = builtins.open
    real_io_open = io.open
    real_os_open = os.open

    def record(value: object) -> None:
        try:
            candidate = os.path.normcase(os.path.abspath(os.fspath(value)))
        except TypeError:
            return
        if candidate == target:
            opened.append(candidate)

    def tracked_open(file, *args, **kwargs):
        record(file)
        return real_open(file, *args, **kwargs)

    def tracked_io_open(file, *args, **kwargs):
        record(file)
        return real_io_open(file, *args, **kwargs)

    def tracked_os_open(path, *args, **kwargs):
        record(path)
        return real_os_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", tracked_open)
    monkeypatch.setattr(io, "open", tracked_io_open)
    monkeypatch.setattr(os, "open", tracked_os_open)
    return opened


def test_hermes_resident_never_opens_or_reads_profile_dotenv(tmp_path, monkeypatch):
    """The profile .env is not a source: it is not opened read, with ambient names also present."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler

    hermes_home = tmp_path / "TEST-hermes-dotenv-poison"
    manifest, _core = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="local",
        agent_workspace="hermes",
        test_mode=False,
    )
    scope_id = next(iter(manifest.scope_ids))
    (manifest.data_directory / "runtime-config.json").write_text(
        json.dumps(_resident_explicit_embedding_config(manifest, scope_id)), encoding="utf-8"
    )
    poison = hermes_home / ".env"
    poison.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", "TEST-ambient")
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )
    opened = _open_observer(monkeypatch, poison)

    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        assert handler.runtime_ready
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
        assert poison not in local_endpoint.entry_files(hermes_home)
    finally:
        handler.close()
    assert opened == []


def test_hermes_resident_rejects_credential_file_pointing_to_profile_dotenv(tmp_path, monkeypatch):
    """Explicit receipt and autostart files must not name the profile's own .env, including via an alias."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler
    from scope_recall.adapters.installation_receipt import RECEIPT_FILENAME
    from scope_recall.runtime.scheduling import copy_task_name, installation_copy_id

    hermes_home = tmp_path / "TEST-hermes-dotenv-file"
    manifest, _core = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="local",
        agent_workspace="hermes",
        test_mode=False,
    )
    binding = manifest
    scope_id = next(iter(manifest.scope_ids))
    runtime_config = manifest.data_directory / "runtime-config.json"
    runtime_config.write_text(json.dumps(_resident_explicit_embedding_config(manifest, scope_id)), encoding="utf-8")
    poison = hermes_home / ".env"
    poison.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", "TEST-ambient")
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )
    for alias in (poison, hermes_home / "sub" / ".." / ".env"):
        _write_resident_receipt(hermes_home, installation_id=binding.installation_id, env_file=alias)
        opened = _open_observer(monkeypatch, poison)
        handler = HermesResidentHandler.from_home(hermes_home)
        try:
            handler.ensure_runtime()
            getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
            assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
        finally:
            handler.close()
        assert opened == []

    (hermes_home / RECEIPT_FILENAME).unlink(missing_ok=True)
    copy_id = installation_copy_id(binding.data_directory, binding.installation_id)
    control = {
        "installation_id": binding.installation_id,
        "enabled": True,
        "copy_id": copy_id,
        "task_name": copy_task_name(copy_id),
        "env_file": str(poison),
    }
    (binding.data_directory / "runtime-autostart.json").write_text(json.dumps(control), encoding="utf-8")
    opened = _open_observer(monkeypatch, poison)
    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
    finally:
        handler.close()
    assert opened == []


def test_hermes_resident_rejects_unverified_or_foreign_credential_sources(tmp_path, monkeypatch):
    """A receipt binding is authoritative: invalid files or foreign receipt identities do not fall back."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler

    hermes_home = tmp_path / "TEST-hermes-credential-boundary"
    manifest, _core = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="local",
        agent_workspace="hermes",
        test_mode=False,
    )
    scope_id = next(iter(manifest.scope_ids))
    (manifest.data_directory / "runtime-config.json").write_text(
        json.dumps(_resident_explicit_embedding_config(manifest, scope_id)), encoding="utf-8"
    )
    invalid_directory = tmp_path / "TEST-credential-is-a-directory"
    invalid_directory.mkdir()
    _write_resident_receipt(hermes_home, installation_id=manifest.installation_id, env_file=invalid_directory)
    monkeypatch.setenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", "TEST-ambient")
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )
    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        assert handler.runtime_ready
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
    finally:
        handler.close()

    valid_credential = tmp_path / "TEST-foreign.env"
    valid_credential.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-foreign\n", encoding="utf-8")
    _write_resident_receipt(
        hermes_home,
        installation_id="foreign-installation",
        env_file=valid_credential,
    )
    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        assert handler.runtime_ready
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") is None
    finally:
        handler.close()


def test_resident_environment_does_not_inherit_other_account_credentials(tmp_path, monkeypatch):
    """Only the resident worker's whitelist is copied; never ambient credential-prefixed variables."""
    from scope_recall.runtime.worker_launch import resident_environment

    _hermes_home, attached = _seed_shared_hermes_store(tmp_path)
    labels = {
        "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY": "TEST-entry-private",
        "SCOPE_RECALL_OTHER_ENTRY_MODEL_KEY": "TEST-other-entry",
        "UNRELATED_HOST_SECRET": "TEST-ambient",
    }
    for name, value in labels.items():
        monkeypatch.setenv(name, value)
    environment = resident_environment()
    assert "PATH" in environment
    assert not (set(labels) & set(environment))


def test_hermes_detach_starts_with_filtered_environment(tmp_path, monkeypatch):
    """A detached Hermes resident does not inherit unrelated ambient credential keys."""
    home = tmp_path / "TEST-hermes-detach-home"
    home.mkdir()
    monkeypatch.setenv("SCOPE_RECALL_OTHER_ENTRY_MODEL_KEY", "TEST-other-entry")
    seen = []

    def start_detached(command, cwd, environment=None):
        seen.append((command, cwd, environment))
        return True

    monkeypatch.setattr(local_endpoint, "start_detached", start_detached)
    assert resident_entry.main(["--home", str(home), "--host", "hermes", "--detach"]) == 0
    assert len(seen) == 1
    environment = seen[0][2]
    assert environment is not None
    assert "SCOPE_RECALL_OTHER_ENTRY_MODEL_KEY" not in environment


def test_hermes_resident_shared_credentials_come_from_library_operator_not_entry_env(tmp_path, monkeypatch):
    """A shared library resident gets the library file, never another entry's private .env or receipt."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler

    hermes_home, attached = _seed_shared_hermes_store(tmp_path)
    scope_id = next(iter(attached.scope_ids))
    (hermes_home / "scope-recall" / "runtime-config.json").write_text(
        json.dumps(_resident_explicit_embedding_config(attached, scope_id)), encoding="utf-8"
    )
    (hermes_home / ".env").write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-entry-private\n", encoding="utf-8")
    private_credential = tmp_path / "TEST-entry-private.env"
    private_credential.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-entry-private\n", encoding="utf-8")
    _write_resident_receipt(hermes_home, installation_id=attached.installation_id, env_file=private_credential)
    library_env = attached.data_directory / ".env"
    library_env.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-library-operator\n", encoding="utf-8")
    monkeypatch.delenv("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )

    handler = HermesResidentHandler.from_home(hermes_home)
    try:
        handler.ensure_runtime()
        assert handler.runtime_ready
        getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
        assert getter("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY") == "TEST-library-operator"
    finally:
        handler.close()


def test_standalone_hermes_resident_does_not_reload_revoked_credential_file(tmp_path, monkeypatch):
    """Authorization is checked on every read; a revoked receipt cannot keep the old credential file alive."""
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler

    hermes_home = tmp_path / "TEST-hermes-resident-revocation"
    binding, _core = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="local",
        agent_workspace="hermes",
        test_mode=False,
    )
    scope_id = next(iter(binding.scope_ids))
    runtime_config = binding.data_directory / "runtime-config.json"
    runtime_config.write_text(json.dumps(_resident_explicit_embedding_config(binding, scope_id)), encoding="utf-8")
    credential_file = tmp_path / "TEST-hermes-resident.env"
    key = "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY"
    credential_file.write_text(f"{key}=TEST-rotated\n", encoding="utf-8")
    _write_resident_receipt(hermes_home, installation_id=binding.installation_id, env_file=credential_file)
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(
        sys.modules,
        "agent.secret_scope",
        SimpleNamespace(get_secret=lambda _name: (_ for _ in ()).throw(AssertionError("must not call secret_scope"))),
    )
    monkeypatch.setattr(resident_entry, "IDLE_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(resident_entry, "_package_state", lambda: "same")

    original_serve = resident_entry.serve
    served = []
    ready = threading.Event()

    def observe_serve(*args, **kwargs):
        endpoint = original_serve(*args, **kwargs)
        if endpoint is not None:
            served.append(endpoint)
            ready.set()
        return endpoint

    monkeypatch.setattr(resident_entry, "serve", observe_serve)
    runner = threading.Thread(
        target=resident_entry._serve_until_idle,
        args=(hermes_home, "hermes", credential_file, 60.0),
        kwargs={"configured": True},
        daemon=True,
    )
    runner.start()
    endpoint = None
    try:
        assert ready.wait(10.0)
        endpoint = served[0]
        warming = [caller._warming for caller in endpoint.routes.values() if caller._warming is not None]
        assert warming, "the resident route warmed its handler"
        for warning in warming:
            assert warning.wait(5.0)
        assert endpoint._credentials is None
        _write_resident_receipt(hermes_home, installation_id="revoked-installation", env_file=credential_file)
        opened = _open_observer(monkeypatch, credential_file)
        endpoint._refresh_credentials()
        assert opened == []
        assert key not in os.environ
        handler = HermesResidentHandler.from_home(hermes_home)
        try:
            handler.ensure_runtime()
            assert handler.runtime_ready
            getter = handler._host_runtime.runtime.auxiliary.query_embedding._credential_getter
            assert getter(key) is None
        finally:
            handler.close()
    finally:
        if endpoint is not None:
            endpoint.last_used = time.monotonic() - 10_000.0
        runner.join(timeout=5.0)
        if endpoint is not None:
            endpoint.stop()


def test_shared_credential_source_control_non_object_without_dotenv_is_empty(tmp_path):
    """A non-object control file is not a control failure and without .env, no source is approved."""
    from scope_recall.adapters.credential_sources import resident_credential_file

    hermes_home, attached = _seed_shared_hermes_store(tmp_path)
    binding = attached.to_binding()
    (hermes_home / ".env").unlink(missing_ok=True)
    (binding.data_directory / ".env").unlink(missing_ok=True)
    for payload in ("[]", "null", '"text"'):
        (binding.data_directory / "runtime-autostart.json").write_text(payload, encoding="utf-8")
        assert resident_credential_file(binding, home=hermes_home, host="hermes") is None


def test_hook_endpoint_rejects_profile_home_dotenv_without_calling_credentials(tmp_path):
    """A passed profile .env is not a credential source and its loader is not run."""
    hermes_home, _manifest = _seed_standalone_hermes_store(tmp_path)
    poison = hermes_home / ".env"
    poison.write_text("SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY=TEST-poison\n", encoding="utf-8")
    called = []
    endpoint = local_endpoint.HookEndpoint(
        hermes_home,
        "hermes",
        env_file=poison,
        credentials=lambda: called.append(True) or {},
        library=True,
    )
    try:
        assert called == []
        assert endpoint._watched == ()
    finally:
        endpoint.stop()


def test_shared_resident_credential_source_follows_control_rotation_and_revocation(tmp_path, monkeypatch):
    """A shared library refreshes credentials from the currently approved file, not its startup path."""
    from scope_recall.runtime.scheduling import copy_task_name, installation_copy_id

    hermes_home, attached = _seed_shared_hermes_store(tmp_path)
    scope_id = next(iter(attached.scope_ids))
    (hermes_home / "scope-recall" / "runtime-config.json").write_text(
        json.dumps(_resident_explicit_embedding_config(attached, scope_id)), encoding="utf-8"
    )
    key = "SCOPE_RECALL_TEST_RESIDENT_EMBED_KEY"
    file_a = tmp_path / "TEST-shared-a.env"
    file_b = tmp_path / "TEST-shared-b.env"
    file_a.write_text(f"{key}=from-a\n", encoding="utf-8")
    file_b.write_text(f"{key}=from-b\n", encoding="utf-8")
    copy_id = installation_copy_id(attached.data_directory, attached.installation_id)

    def write_control(env_file: Path):
        control = {
            "installation_id": attached.installation_id,
            "enabled": True,
            "copy_id": copy_id,
            "task_name": copy_task_name(copy_id),
            "env_file": str(env_file),
        }
        (attached.data_directory / "runtime-autostart.json").write_text(json.dumps(control), encoding="utf-8")

    write_control(file_a)
    monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(resident_entry, "IDLE_CHECK_SECONDS", 0.05)
    monkeypatch.setattr(resident_entry, "_package_state", lambda: "same")
    original_serve = resident_entry.serve
    served = []
    ready = threading.Event()

    def observe_serve(*args, **kwargs):
        endpoint = original_serve(*args, **kwargs)
        if endpoint is not None:
            served.append(endpoint)
            ready.set()
        return endpoint

    monkeypatch.setattr(resident_entry, "serve", observe_serve)
    runner = threading.Thread(
        target=resident_entry._serve_until_idle,
        args=(hermes_home, "hermes", file_a, 60.0),
        kwargs={"configured": True},
        daemon=True,
    )
    runner.start()
    endpoint = None
    try:
        assert ready.wait(10.0)
        endpoint = served[0]
        assert os.environ.get(key) == "from-a"
        write_control(file_b)
        file_a.write_text(f"{key}=from-a-later\n", encoding="utf-8")
        opened_a = _open_observer(monkeypatch, file_a)
        endpoint._refresh_credentials()
        assert opened_a == []
        assert os.environ.get(key) == "from-b"
        file_b.write_text(f"{key}=from-b-rotated\n", encoding="utf-8")
        endpoint._refresh_credentials()
        assert os.environ.get(key) == "from-b-rotated"
        poison = hermes_home / ".env"
        poison.write_text(f"{key}=from-home\n", encoding="utf-8")
        write_control(poison)
        endpoint._refresh_credentials()
        assert key not in os.environ
    finally:
        if endpoint is not None:
            endpoint.last_used = time.monotonic() - 10_000.0
        runner.join(timeout=5.0)
        if endpoint is not None:
            endpoint.stop()
        os.environ.pop(key, None)


@pytest.mark.parametrize(
    "failure_mode",
    ["socket_late", "server_deadline_exceeded", "resident_incomplete_deadline", "resident_exception_deadline"],
)
def test_prefetch_resident_timeout_delivers_brief_without_second_in_process_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    """When resident recall times out during prefetch, Hermes does not launch a second 5 s in-process recall."""
    hermes_home, _attached = _seed_shared_hermes_store(tmp_path)
    provider = ScopeRecallHermesAdapter()
    provider.initialize(
        "TEST-timeout-cli",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )
    budgets_seen: list[float] = []

    class FakeTimeoutRecaller:
        def __init__(self, _home: Path, _host: str) -> None:
            self.outcome: str | None = None

        def __call__(self, _payload, _refs, _fences, budget_seconds: float):
            budgets_seen.append(budget_seconds)
            if failure_mode == "socket_late":
                self.outcome = "late"
                return None
            self.outcome = "answered"
            if failure_mode == "resident_incomplete_deadline":
                return {"packet": None}, {
                    "last_reason": "recall_incomplete",
                    "recall_error_detail": "deadline_exceeded_collect",
                }
            if failure_mode == "resident_exception_deadline":
                return {"packet": None}, {
                    "last_reason": "recall_exception",
                    "recall_error_detail": "ContractError:DEADLINE_EXCEEDED",
                }
            return {"packet": None}, {"last_reason": "deadline_exceeded"}

    try:
        monkeypatch.setattr(local_endpoint, "Recaller", FakeTimeoutRecaller)
        monkeypatch.setattr(
            provider._require_core(),
            "recall_packet",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not rerun recall_packet after timeout")),
        )
        provider.on_turn_start(1, "OrchidVault policy check", session_id="TEST-timeout-cli")
        text = provider.prefetch("What is the OrchidVault policy?", session_id="TEST-timeout-cli")
        assert isinstance(text, str)
        assert len(budgets_seen) == 1
        assert 5.5 <= budgets_seen[0] <= 6.5
    finally:
        provider.shutdown()


def test_prefetch_resident_refused_falls_back_to_in_process_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fast HTTP 400 refusal (e.g. >64 current_refs) preserves in-process recall fallback."""
    hermes_home, _attached = _seed_shared_hermes_store(tmp_path)
    provider = ScopeRecallHermesAdapter()
    provider.initialize(
        "TEST-refused-cli",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )

    class FakeRefusedRecaller:
        def __init__(self, _home: Path, _host: str) -> None:
            self.outcome: str | None = None

        def __call__(self, _payload, _refs, _fences, _budget_seconds: float):
            self.outcome = "refused"
            return None

    try:
        monkeypatch.setattr(local_endpoint, "Recaller", FakeRefusedRecaller)
        provider.on_turn_start(1, "OrchidVault policy check", session_id="TEST-refused-cli")
        text = provider.prefetch("What is the OrchidVault policy?", session_id="TEST-refused-cli")
        assert "private passphrase policy" in text
    finally:
        provider.shutdown()


def test_prefetch_cold_starts_hermes_resident_and_waits_within_bounded_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no resident is running on a Hermes recall, prefetch starts it on demand and waits within its cap."""
    hermes_home, _attached = _seed_shared_hermes_store(tmp_path)
    provider = ScopeRecallHermesAdapter()
    provider.initialize(
        "TEST-cold-start-cli",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )
    ensure_calls: list[tuple[Path, str, int]] = []
    ensure_environments: list[dict[str, str] | None] = []
    waits: list[float] = []
    ready = {"up": False}
    monkeypatch.setenv("SCOPE_RECALL_OTHER_ENTRY_MODEL_KEY", "TEST-other-entry")

    def fake_ensure(home, host, *, minutes, env_file=None, replace=False, environment=None):
        ensure_calls.append((Path(home), host, minutes))
        ensure_environments.append(environment)
        ready["up"] = True
        return "started"

    class FakeColdStartRecaller:
        def __init__(self, _home: Path, _host: str) -> None:
            self.outcome: str | None = None

        def wait_for_endpoint(self, timeout_seconds: float, *, poll_seconds: float = 0.05) -> bool:
            waits.append(timeout_seconds)
            return ready["up"]

        def __call__(self, _payload, _refs, _fences, budget_seconds: float):
            if not ready["up"]:
                self.outcome = "none"
                return None
            self.outcome = "answered"
            return (
                {
                    "packet": {"request_id": "TEST-cold-req", "status": "ok", "items": [], "gaps": []},
                    "canonical_text": '{"items":[]}',
                    "render_ref": None,
                    "context": {"items": []},
                },
                {"last_reason": "answered"},
            )

    try:
        monkeypatch.setattr(local_endpoint, "ensure_resident", fake_ensure)
        monkeypatch.setattr(local_endpoint, "Recaller", FakeColdStartRecaller)
        monkeypatch.setattr(
            provider._require_core(),
            "recall_packet",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should answer via cold-started resident")),
        )
        provider.on_turn_start(1, "OrchidVault policy check", session_id="TEST-cold-start-cli")
        text = provider.prefetch("What is the OrchidVault policy?", session_id="TEST-cold-start-cli")
        assert isinstance(text, str)
        assert len(ensure_calls) == 1
        assert ensure_calls[0][1:] == ("hermes", 120)
        assert ensure_environments[0] is not None
        assert "SCOPE_RECALL_OTHER_ENTRY_MODEL_KEY" not in ensure_environments[0]
        assert len(waits) == 1 and 0.0 < waits[0] <= 2.0
    finally:
        provider.shutdown()


def test_prefetch_cold_start_does_not_repeat_wait_after_stale_recent_stamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a crashed launch (>5 s ago, no lock), ``recent`` skips the 2 s wait and falls back immediately."""
    import os

    hermes_home, _attached = _seed_shared_hermes_store(tmp_path)
    folder = local_endpoint.endpoints(hermes_home)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "resident.start"
    stamp.write_text("999999", encoding="ascii")
    old = time.time() - 20.0
    os.utime(stamp, (old, old))

    provider = ScopeRecallHermesAdapter()
    provider.initialize(
        "TEST-stale-recent-cli",
        hermes_home=str(hermes_home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
    )
    waits: list[float] = []

    class FakeNeverUpRecaller:
        def __init__(self, _home: Path, _host: str) -> None:
            self.outcome: str | None = None

        def wait_for_endpoint(self, timeout_seconds: float, *, poll_seconds: float = 0.05) -> bool:
            waits.append(timeout_seconds)
            return False

        def __call__(self, _payload, _refs, _fences, budget_seconds: float):
            self.outcome = "none"
            return None

    try:
        monkeypatch.setattr(local_endpoint, "Recaller", FakeNeverUpRecaller)
        provider.on_turn_start(1, "OrchidVault policy check", session_id="TEST-stale-recent-cli")
        text = provider.prefetch("What is the OrchidVault policy?", session_id="TEST-stale-recent-cli")
        assert "private passphrase policy" in text
        assert waits == [], "must not waste 2 s waiting after a stale crashed launch stamp"
    finally:
        provider.shutdown()
