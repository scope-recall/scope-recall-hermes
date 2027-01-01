"""Worker-owned resident recall process, with a single lock for the shared library.

Every local entry uses the same signed loopback endpoint. Entry grants and private intervals are checked by each
request's normal handler. An idle, disabled, replaced or stuck process releases its routes and exits.
"""

from __future__ import annotations

if __name__ == "__main__":
    from ...core.process_environment import configure_numeric_threads

    configure_numeric_threads()

import argparse
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from ... import _version
from ..._version import __version__
from ...core.backup_primitives import atomic_write
from ...core.file_lock import advisory_file_lock
from ...host_registry import RESIDENT_HOSTS
from ...runtime.running_code import version_on_disk
from ...runtime.worker_entry import host_process_credential_environment
from .local_endpoint import (
    endpoints,
    load_resident_target,
    package_upgrading,
    remove_quietly,
    resident_alive,
    resident_lock,
    resident_record,
    serve,
    stop_residents,
)

#: How often the server looks whether it should end: idle long enough, its minutes now 0, its package replaced, or a
#: recall stuck too long.
IDLE_CHECK_SECONDS = 30.0
#: Checks in a row whose files could not be read before the server ends: one read caught mid-save, or held for a
#: moment by a scanner, would end a warm server, and files gone for good end it a check later.
UNSURE_CHECKS = 2
#: How long a recall may run past its time before the server ends.  Such a server tells every hook it is busy, and the
#: marks of live client processes would keep it up, cold for every prompt, for as long as the client ran; ended, it
#: is started anew by the next look.
STUCK_END_SECONDS = 300.0
#: How long a starting server waits for the entry's lock.  A hook that looks whether one runs holds it for a moment
#: (``local_endpoint.resident_running``); waiting only a quarter of a second, a start would give way to a busy machine's
#: look, and the start stamp would then keep the entry without a server for a minute.  One of another version this
#: server or a hook stopped holds it until the system has ended that process.
LOCK_WAIT_SECONDS = 3.0
STOPPED_WAIT_SECONDS = 5.0
#: A mark of a live client process further ahead of the clock than this is a clock set back, not a mark; one just made
#: can read a little ahead.
FUTURE_MARK_SECONDS = 60.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scope Recall resident prompt recall server")
    parser.add_argument("--home", type=Path, required=True, help="Absolute home of a local or shared-store entry")
    parser.add_argument("--host", choices=RESIDENT_HOSTS, required=True)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Absolute file holding the credential names the runtime config declares",
    )
    # For tests: an idle end in seconds instead of the configured minutes.
    parser.add_argument("--idle-seconds", type=float, default=None, help=argparse.SUPPRESS)
    # Start the server from this process and end at once (``local_endpoint.ensure_resident``).
    parser.add_argument("--detach", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    home = args.home.expanduser()
    if not home.is_absolute() or (args.env_file is not None and not args.env_file.is_absolute()):
        return 2
    if args.detach:
        # Started by the client's MCP server, which lives as long as the conversation, the server would be its child:
        # WorkBuddy ending the conversation's process tree would end it too.  Started from this process, which ends
        # now, it has no living parent in that tree.
        from .local_endpoint import start_detached

        command = [
            sys.executable,
            "-I",
            "-m",
            "scope_recall.adapters.codex.resident_entry",
            "--home",
            str(home),
            "--host",
            args.host,
        ]
        if args.env_file is not None:
            command += ["--env-file", str(args.env_file)]
        if args.host == "hermes":
            from ...runtime.worker_launch import resident_environment

            return 0 if start_detached(command, cwd=endpoints(home), environment=resident_environment()) else 1
        return 0 if start_detached(command, cwd=endpoints(home)) else 1
    configured = args.idle_seconds is None
    from .store_service import library_minutes

    idle = (
        (library_minutes(load_resident_target(home, args.host).to_binding()) or 0) * 60.0
        if configured
        else args.idle_seconds
    )
    if idle <= 0 or package_upgrading():
        return 0  # none kept, or the package being replaced: a later look starts one from the new files
    # One of another version runs the code it was started with, and hooks ask it nothing.  The
    # prompt hook stops one that holds the lock before it starts this one; one that took the lock meanwhile ends here.
    stopped = stop_residents(home, args.host, other_versions=True)
    try:
        with advisory_file_lock(
            resident_lock(home, args.host), timeout_seconds=STOPPED_WAIT_SECONDS if stopped else LOCK_WAIT_SECONDS
        ):
            return _serve_until_idle(home, args.host, args.env_file, idle, configured=configured)
    except TimeoutError:
        return 0  # another resident server of this entry and client runs


def _credential_config_paths(config) -> list[Path]:
    """The runtime configs whose declared keys the resident may load."""
    binding = config.to_binding()
    paths = [config.runtime_config_path]
    if binding.installation_kind != "shared":
        return paths
    from .store_service import resident_entries

    try:
        seen = {config.runtime_config_path.resolve()}
    except OSError:
        seen = set()
    for entry_config, _stamp in resident_entries(binding):
        try:
            resolved = entry_config.runtime_config_path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        paths.append(resolved)
    return paths


def _load_credentials(config, env_file: Path) -> dict[str, str]:
    merged: dict[str, str] = {}
    primary_ok = False
    for rc_path in _credential_config_paths(config):
        try:
            merged.update(host_process_credential_environment(rc_path, env_file))
            primary_ok = True
        except (OSError, ValueError):
            continue
    if not primary_ok:
        raise ValueError("credential_config_unreadable")
    return merged


def _build_credential_loader(config, env_file: Path) -> Callable[[], dict[str, str]]:
    """Build a resilient credential loader for one explicit credential-file path."""

    def load_credentials() -> dict[str, str]:
        return _load_credentials(config, env_file)

    return load_credentials


def _build_shared_credential_source(config, home: Path, host: str):
    from ..credential_sources import CredentialSource, credential_source_stamp, resident_credential_file

    binding = config.to_binding()

    def current_file() -> Path | None:
        return resident_credential_file(binding, home=home, host=host)

    def load_credentials() -> dict[str, str]:
        env_file = current_file()
        if env_file is None:
            return {}
        return _load_credentials(config, env_file)

    def stamp() -> object:
        return credential_source_stamp(binding, current_file())

    return CredentialSource(load_credentials, stamp)


def _serve_until_idle(home: Path, host: str, env_file: Path | None, idle: float, *, configured: bool) -> int:
    from ..credential_sources import is_profile_source

    config = load_resident_target(home, host)
    binding = config.to_binding()
    if binding.installation_kind == "shared":
        # A shared library's operator file is resolved and approved at every refresh.
        env_file = None
        credentials = _build_shared_credential_source(config, Path(home), host)
    elif host == "hermes":
        # Hermes reads its own dynamically verified credential file; the generic loader would be a second source.
        env_file = None
        credentials = None
    else:
        if env_file is not None and is_profile_source(binding, env_file, home=home, host=host):
            env_file = None
        credentials = _build_credential_loader(config, env_file) if env_file is not None else None

    endpoint = serve(
        home,
        host,
        env_file=env_file,
        runtime_config=config.runtime_config_path,
        credentials=credentials,
        warm=True,
        resident=True,
        library=True,
    )
    if endpoint is None:
        return 1
    record = resident_record(home, host)
    _keep_record(record, "*")
    alive = resident_alive(home, host)
    stopped = threading.Event()
    unsure = 0
    try:
        while not stopped.wait(min(IDLE_CHECK_SECONDS, idle)):
            try:
                from ...vector.sqlite_store import release_stale_readonly_mappings

                release_stale_readonly_mappings()
            except Exception:  # noqa: BLE001 - periodic mmap reap is best-effort hygiene
                pass
            package = _package_state()
            if configured:
                from .store_service import library_minutes

                try:
                    minutes = library_minutes(config.to_binding(), missing=None)
                except (OSError, ValueError, RuntimeError):
                    minutes = None
            else:
                minutes = None
            if minutes is not None:
                # A change of the entry's minutes is taken here: otherwise, set to 0 to free the server's memory, it
                # would keep serving, and every prompt would put its end off.
                idle = minutes * 60.0
            unsure = unsure + 1 if package == "unknown" or (configured and minutes is None) else 0
            if (
                idle <= 0
                or package == "replaced"
                or unsure >= UNSURE_CHECKS
                or endpoint.stuck_for() >= STUCK_END_SECONDS
                or _idle_seconds(endpoint.last_used, alive) >= idle
            ):
                break
    finally:
        # The record goes last: ``stop`` can wait for a stuck recall, and ``resident stop`` finds the server by it.
        endpoint.stop()
        remove_quietly(record)
    return 0


def _keep_record(path: Path, host: str) -> None:
    """This server's process id, start and version beside the lock it holds (``local_endpoint.resident_record``)."""
    from ...runtime.process_probe import probe_process

    record = {"host": host, "pid": os.getpid(), "start": probe_process(os.getpid()).start_token, "version": __version__}
    try:
        atomic_write(path, json.dumps(record).encode("utf-8"))
    except OSError:
        pass  # its name says the same, until a hook removes that


def _package_state() -> str:
    """``same``; ``replaced`` when the package on disk is no longer the one this server runs (an upgrade replaced it, or
    an uninstall took it away); ``unknown`` when its version could not be read just now.  A server of the old version
    would keep the entry's lock against every one of the new version until its idle end, while hooks ask it nothing."""
    folder = Path(_version.__file__).resolve().parent
    try:
        (folder / "_version.py").stat()
    except FileNotFoundError:
        return "replaced"
    except OSError:
        return "unknown"
    version = version_on_disk(folder)
    if version is None:
        return "unknown"  # held, or caught being written
    return "same" if version == _version.__version__ else "replaced"


def _idle_seconds(last_used: float, alive: Path) -> float:
    """Seconds since the last prompt's recall (``last_used``, by the monotonic clock) or the last mark of a live client
    process (``alive``), whichever came later.  A mark from the future, a clock set back, counts as none: it would keep
    the server up until the clock passed it."""
    idle = time.monotonic() - last_used
    try:
        age = time.time() - alive.stat().st_mtime
    except OSError:
        return idle
    return min(idle, max(age, 0.0)) if age > -FUTURE_MARK_SECONDS else idle


if __name__ == "__main__":
    raise SystemExit(main())
