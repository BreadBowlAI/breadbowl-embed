"""Stored credentials written by ``breadbowl login``.

The file is ``$XDG_CONFIG_HOME/breadbowl/credentials.json`` (``~/.config/breadbowl/`` when
``XDG_CONFIG_HOME`` is unset), created with mode 0600 in a 0700 directory. Clients read it last:
an explicit argument wins over ``BREADBOWL_API_KEY``/``BREADBOWL_BASE_URL``, which win over
the file. The stored base URL is used only together with the stored key.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import warnings
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "StoredCredentials",
    "config_dir",
    "credentials_path",
    "load_credentials",
    "save_credentials",
    "delete_credentials",
]

FILE_NAME = "credentials.json"


@dataclass(frozen=True)
class StoredCredentials:
    api_key: str | None = None
    base_url: str | None = None

    def __repr__(self) -> str:  # never show the key
        return f"StoredCredentials(api_key={'***' if self.api_key else None}, base_url={self.base_url!r})"


def config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg and os.path.isabs(xdg) else Path.home() / ".config"
    return base / "breadbowl"


def credentials_path() -> Path:
    return config_dir() / FILE_NAME


def load_credentials(path: Path | None = None) -> StoredCredentials | None:
    """The stored credentials, or ``None`` when there are none (or the file is unreadable)."""
    path = path or credentials_path()
    try:
        raw = path.read_text(encoding="utf-8")
        mode = path.stat().st_mode
    except OSError:
        return None
    if os.name == "posix" and mode & (stat.S_IRWXG | stat.S_IRWXO):
        warnings.warn(
            f"{path} is readable by other users; run `chmod 600 {path}`",
            stacklevel=3,
        )
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    key = data.get("api_key")
    url = data.get("base_url")
    return StoredCredentials(
        api_key=key if isinstance(key, str) and key else None,
        base_url=url if isinstance(url, str) and url else None,
    )


def save_credentials(api_key: str, base_url: str | None = None, path: Path | None = None) -> Path:
    """Write the credentials atomically with mode 0600 (the directory gets 0700)."""
    path = path or credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path.parent, 0o700)
    body = json.dumps({"api_key": api_key, **({"base_url": base_url} if base_url else {})}, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(body)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, 0o600)  # in case the umask or the platform widened it
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    return path


def delete_credentials(path: Path | None = None) -> bool:
    """Remove the stored credentials; ``False`` when there were none."""
    path = path or credentials_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
