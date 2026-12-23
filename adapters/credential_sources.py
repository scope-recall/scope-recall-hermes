"""Explicit credential-file selection shared by resident recall and host adapters.

A credential file is explicit only when it is bound by the entry's verified receipt
or by a validated autostart control file, or to the store operator's for a shared
library. A Hermes profile's own ``.env`` is never an implicit plugin source.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ..runtime.instance_config import bindings_match
from ..runtime.scheduling import control_path, read_control
from ..runtime.worker_entry import credential_environment, load_config
from .attachment_paths import HermesIdentityError
from .installation import MANIFEST_FILENAME
from .installation_receipt import read_local_receipt, receipt_identity_matches, verified_env_file
from .shared_entries import read_shared_payload


class CredentialSource:
    """A callable credential mapping whose stamp describes the inputs it reads now."""

    def __init__(self, load: Callable[[], dict[str, str]], stamp: Callable[[], object]) -> None:
        self._load = load
        self._stamp = stamp

    def __call__(self) -> dict[str, str]:
        return self._load()

    def stamp(self) -> object:
        return self._stamp()


def _matching_config(binding, config_path) -> object | None:
    if config_path is None:
        return None
    try:
        config = load_config(config_path)
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        return config if bindings_match(binding, config.binding) else None
    except OSError:
        return None


def _candidate_text(raw: object) -> str | None:
    if isinstance(raw, Path):
        try:
            return os.fspath(raw.expanduser())
        except (OSError, RuntimeError, ValueError):
            return None
    if type(raw) is str and raw.strip():
        return raw.strip()
    return None


def _same_local_path(candidate: object, target: Path) -> bool:
    text = _candidate_text(candidate)
    if text is None:
        return False
    try:
        left = os.path.abspath(Path(text).expanduser())
        right = os.path.abspath(target)
    except (OSError, RuntimeError, ValueError):
        return False
    return os.path.normcase(left) == os.path.normcase(right)


def is_hermes_profile_env_file(raw: object, home: Path | str | None) -> bool:
    """Whether a path names the Hermes profile's own ``.env`` without touching it."""
    if home is None or raw is None:
        return False
    try:
        target = Path(home).expanduser() / ".env"
    except (OSError, RuntimeError, ValueError):
        return False
    return _same_local_path(raw, target)


def _shared_entry_homes(binding) -> list[Path] | None:
    if binding is None or binding.installation_kind != "shared":
        return []
    try:
        payload = read_shared_payload(binding.data_directory)
        homes = []
        for entry in payload.get("entries", ()):
            if (
                isinstance(entry, dict)
                and entry.get("host") == "hermes"
                and isinstance(entry.get("home"), str)
                and entry["home"].strip()
            ):
                homes.append(Path(entry["home"]).expanduser())
        return homes
    except (HermesIdentityError, OSError, RuntimeError, TypeError, ValueError):
        return None


def is_profile_source(binding, raw: object, *, home: Path | str | None, host: str) -> bool:
    """Whether ``raw`` names a Hermes profile file that must not be a plugin source."""
    homes: list[Path | str] = []
    if binding is not None and binding.installation_kind == "shared":
        shared_homes = _shared_entry_homes(binding)
        if shared_homes is None:
            return True
        homes.extend(shared_homes)
    if host == "hermes" and home is not None:
        homes.append(home)
    return any(is_hermes_profile_env_file(raw, entry_home) for entry_home in homes)


def validated_credential_file(binding, raw: object, *, home: Path | str | None, host: str) -> Path | None:
    """Validate a local credential file under the shared profile policy."""
    if raw is None or _candidate_text(raw) is None or is_profile_source(binding, raw, home=home, host=host):
        return None
    return verified_env_file(raw)


def _control_env_file(binding) -> object | None:
    try:
        control = read_control(SimpleNamespace(binding=binding))
    except (HermesIdentityError, OSError, RuntimeError, TypeError, ValueError):
        return None
    return control.get("env_file") if isinstance(control, dict) else None


def resident_credential_file(binding, *, home: Path | str, host: str) -> Path | None:
    """Return the entry's explicit credential file, or ``None`` when none is safely bound."""
    if binding.installation_kind == "shared":
        source = validated_credential_file(binding, _control_env_file(binding), home=home, host=host)
        if source is not None:
            return source
        return validated_credential_file(binding, Path(binding.data_directory) / ".env", home=home, host=host)

    home_path = Path(home)
    receipt = read_local_receipt(home_path)
    if receipt is not None and receipt_identity_matches(
        receipt, instance_root=home_path, installation_id=binding.installation_id, host=host
    ):
        source = validated_credential_file(binding, receipt.get("env_file"), home=home, host=host)
        if source is not None:
            return source
    source = validated_credential_file(binding, _control_env_file(binding), home=home, host=host)
    if source is not None:
        return source
    if host != "hermes":
        return validated_credential_file(binding, home_path / ".env", home=home, host=host)
    return None


def resident_launch_env_file(binding, *, home: Path | str, host: str) -> Path | None:
    """Credential file for a resident launch; Hermes standalone reads its own authorized source."""
    if host == "hermes" and binding.installation_kind != "shared":
        return None
    return resident_credential_file(binding, home=home, host=host)


def _path_stamp(path: Path | str | None) -> tuple[str, tuple[int, int, int] | None] | None:
    if path is None:
        return None
    try:
        expanded = Path(path).expanduser()
        candidate = os.path.normcase(os.path.abspath(os.fspath(expanded)))
    except (OSError, RuntimeError, TypeError, ValueError):
        return None
    try:
        info = expanded.stat()
    except OSError:
        return (candidate, None)
    return (candidate, (getattr(info, "st_ino", 0), info.st_mtime_ns, info.st_size))


def credential_source_stamp(binding, path: Path | None) -> tuple:
    """Fingerprint the shared approval inputs and the currently resolved credential file."""
    parts: list[object] = []
    if binding is not None and binding.installation_kind == "shared":
        parts.append(_path_stamp(control_path(SimpleNamespace(binding=binding))))
        parts.append(_path_stamp(Path(binding.data_directory) / MANIFEST_FILENAME))
    parts.append(_path_stamp(path))
    return tuple(parts)


def resident_credential_getter(binding, config_path: Path | str, *, home: Path | str, host: str):
    """Get declared route credentials for a resident, re-read after rotation or revocation."""

    def getter(name: str) -> str | None:
        config = _matching_config(binding, config_path)
        if config is None:
            return None
        source = resident_credential_file(binding, home=home, host=host)
        if source is None:
            return None
        try:
            return credential_environment(config, str(source)).get(name)
        except (OSError, ValueError):
            return None

    return getter


def _stat_stamp(path: Path | None) -> tuple[int, int] | None:
    if path is None:
        return None
    try:
        info = path.stat()
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size)


def _entry_source_file(entry_home: Path, config, host: str | None) -> Path | None:
    receipt = read_local_receipt(entry_home)
    if receipt is None:
        return None
    expected_host = host or config.host_adapter
    if expected_host is None:
        recorded_host = receipt.get("host")
        expected_host = recorded_host if type(recorded_host) is str and recorded_host else None
    if expected_host is None or not receipt_identity_matches(
        receipt, instance_root=entry_home, installation_id=config.binding.installation_id, host=expected_host
    ):
        return None
    return validated_credential_file(config.binding, receipt.get("env_file"), home=entry_home, host=expected_host)


def entry_credential_getter(home: Path | str, config_path: Path | str | None, *, host: str | None = None):
    """Non-Hermes shared-entry contract: a receipt's explicit file, then process environment fallback."""
    try:
        resolved_home = Path(home).expanduser()
        resolved_config = Path(str(config_path)).expanduser() if config_path is not None else None
    except (OSError, RuntimeError, ValueError):
        return os.environ.get
    lock = threading.Lock()
    cached_stamp: tuple[Any, ...] | None = None
    cached_values: dict[str, str] = {}

    def getter(name: str) -> str | None:
        nonlocal cached_stamp, cached_values
        if resolved_config is not None:
            try:
                config = load_config(resolved_config)
            except (OSError, RuntimeError, ValueError):
                config = None
            if config is not None:
                source = _entry_source_file(resolved_home, config, host)
                if source is not None:
                    stamp = (str(source), _stat_stamp(source), _stat_stamp(resolved_config))
                    with lock:
                        if stamp != cached_stamp:
                            try:
                                cached_values = dict(credential_environment(config, str(source)))
                            except (OSError, ValueError):
                                cached_values = {}
                            cached_stamp = stamp
                        found = cached_values.get(name)
                        if found:
                            return found
        return os.environ.get(name)

    return getter
