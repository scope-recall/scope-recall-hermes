"""A shared store's worker runs on the store's own timer: the doctor and worker-command both say so."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scope_recall.maintenance import doctor
from scope_recall.maintenance.doctor_report import DoctorReport
from scope_recall.maintenance.setup_apply import _worker


def _report(pending: int) -> DoctorReport:
    return DoctorReport(host="hermes", status="ok", pending_work=pending)


def _worker_command(tmp_path: Path, runtime_config: dict) -> dict:
    path = tmp_path / "runtime-config.json"
    path.write_text(json.dumps(runtime_config), encoding="utf-8")
    return _worker(SimpleNamespace(), path, "python", [], None)


def test_the_doctor_flags_a_shared_store_whose_worker_has_no_timer(tmp_path: Path):
    report = _report(12)
    doctor._check_autostart(report, SimpleNamespace(installation_kind="shared"), tmp_path)
    assert "shared_worker_no_wake" in report.capability_gaps
    [check] = report.checks
    assert check["name"] == "autostart" and check["result"] == "not_registered"
    assert "autostart enable" in check["detail"]


def test_an_idle_shared_store_without_a_timer_is_reported_and_not_degraded(tmp_path: Path):
    report = _report(0)
    doctor._check_autostart(report, SimpleNamespace(installation_kind="shared"), tmp_path)
    assert report.capability_gaps == []
    assert [check["result"] for check in report.checks] == ["idle"]


def test_a_local_store_is_not_asked_for_a_timer(tmp_path: Path):
    report = _report(12)
    doctor._check_autostart(report, SimpleNamespace(installation_kind="local"), tmp_path)
    assert report.capability_gaps == [] and report.checks == []


def test_worker_command_names_the_timer_for_a_shared_store(tmp_path: Path):
    value = _worker_command(tmp_path, {"binding": {"installation_kind": "shared"}, "supervisor_enabled": True})
    assert "autostart enable" in value["explanation"]
    assert "hooks" not in value["explanation"]


def test_worker_command_keeps_the_hook_wake_for_a_local_store(tmp_path: Path):
    value = _worker_command(tmp_path, {"binding": {"installation_kind": "local"}, "supervisor_enabled": True})
    assert value["explanation"] == "Host hooks wake bounded worker passes."


def test_a_manual_worker_keeps_its_command_instruction(tmp_path: Path):
    value = _worker_command(tmp_path, {"binding": {"installation_kind": "shared"}, "supervisor_enabled": False})
    assert value["mode"] == "manual"
    assert value["explanation"] == "Run this command to process queued memory."
