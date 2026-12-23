"""Read and verify installation receipts shared by installers and capture authorization."""

from __future__ import annotations

import hashlib
import json
import stat
from pathlib import Path

from .attachment_paths import UnverifiedAttachmentPath, local_attachment_stat, same_local_path
from .audiences import HermesIdentityError

RECEIPT_FILENAME = ".scope-recall-install-receipt.json"
RECEIPT_SCHEMA = "scope-recall.install-receipt.v1"
_MAX_RECEIPT_BYTES = 65536
_MAX_ENV_FILE_BYTES = 1048576


def receipt_digest(payload: dict) -> str:
    """Hash every receipt field except its digest, using the installer's canonical encoding."""
    body = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def read_receipt(instance_root: Path, *, error: type[Exception] = ValueError) -> dict | None:
    """Return a verified receipt or None when absent; unreadable or invalid records raise error."""
    path = instance_root / RECEIPT_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise error("existing install receipt is unreadable") from exc
    if not isinstance(payload, dict):
        raise error("existing install receipt is invalid")
    if payload.get("schema_version") != RECEIPT_SCHEMA:
        raise error("existing install receipt schema mismatch")
    digest = payload.get("receipt_sha256")
    if type(digest) is not str or not digest:
        raise error("receipt digest missing")
    if receipt_digest(payload) != digest:
        raise error("receipt digest mismatch")
    return payload


def read_local_receipt(instance_root: Path) -> dict | None:
    """Read a verified receipt only when its path is a regular local file."""
    try:
        info = local_attachment_stat(Path(instance_root) / RECEIPT_FILENAME)
        if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_RECEIPT_BYTES:
            return None
        return read_receipt(Path(instance_root))
    except (HermesIdentityError, UnverifiedAttachmentPath, OSError, ValueError):
        return None


def verified_env_file(raw: object) -> Path | None:
    """Validate a local, regular, link-free environment file on this machine."""
    try:
        if isinstance(raw, Path):
            candidate = raw.expanduser()
        elif type(raw) is str and raw.strip():
            candidate = Path(raw.strip()).expanduser()
        else:
            return None
        info = local_attachment_stat(candidate)
    except (HermesIdentityError, UnverifiedAttachmentPath, OSError, RuntimeError, ValueError):
        return None
    if info is None or not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_ENV_FILE_BYTES:
        return None
    return candidate


def receipt_identity_matches(receipt: dict | None, *, instance_root: Path, installation_id: str, host: str) -> bool:
    """Whether a verified receipt belongs to this installation and host."""
    if not isinstance(receipt, dict):
        return False
    if receipt.get("installation_id") != installation_id or receipt.get("host") != host:
        return False
    recorded_root = receipt.get("instance_root")
    if type(recorded_root) is not str:
        return False
    try:
        return same_local_path(Path(recorded_root), instance_root)
    except (HermesIdentityError, UnverifiedAttachmentPath, OSError, RuntimeError, ValueError):
        return False
