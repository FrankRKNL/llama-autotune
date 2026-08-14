from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import _filelock
from .errors import AutotuneError, CommandError
from .types import CommandResult

_SAFE_NAME = re.compile(r"[^a-zA-Z0-9_.-]+")


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def slugify(value: str, *, maximum: int = 63) -> str:
    cleaned = _SAFE_NAME.sub("-", value.strip()).strip("-.").lower()
    return (cleaned or "study")[:maximum]


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def json_fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temp_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        _fsync_directory(path.parent)
    finally:
        temp_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = canonical_json(value) + "\n"
    descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        _write_all(descriptor, line.encode("utf-8"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def exclusive_file_lock(path: Path, *, purpose: str) -> Iterator[None]:
    """Hold a non-blocking process lock on a stable inode.

    The lock file deliberately remains after release. Deleting it would allow a
    second process to lock a replacement inode while the first process still
    owns the original one.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        _filelock.ensure_lock_byte(descriptor)
        try:
            _filelock.lock_exclusive_nonblocking(descriptor)
            locked = True
        except BlockingIOError as exc:
            owner = _filelock.read_owner_payload(descriptor)
            detail = f" ({owner})" if owner else ""
            raise AutotuneError(f"{purpose} is already active{detail}") from exc
        owner = canonical_json(
            {
                "pid": os.getpid(),
                "purpose": purpose,
                "acquired_at": utc_now(),
            }
        )
        _filelock.write_owner_payload(descriptor, owner)
        yield
    finally:
        if locked:
            _filelock.unlock(descriptor)
        os.close(descriptor)


def run_command(
    args: Sequence[str],
    *,
    timeout: float = 60,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    check: bool = False,
) -> CommandResult:
    if not args or any(not isinstance(item, str) or "\x00" in item for item in args):
        raise ValueError("command arguments must be non-empty NUL-free strings")
    merged_env = os.environ.copy()
    if env:
        merged_env.update({str(key): str(value) for key, value in env.items()})
    started_wall = utc_now()
    started = time.monotonic()
    timed_out = False
    try:
        process = subprocess.run(
            list(args),
            cwd=cwd,
            env=merged_env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
        returncode = process.returncode
        stdout, stderr = process.stdout, process.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode = 124
        stdout = _decode_timeout_stream(exc.stdout)
        stderr = _decode_timeout_stream(exc.stderr)
    ended = time.monotonic()
    result = CommandResult(
        args=tuple(args),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        started_at=started_wall,
        ended_at=utc_now(),
        duration_seconds=ended - started,
        timed_out=timed_out,
    )
    if check and returncode:
        suffix = " (timed out)" if timed_out else ""
        raise CommandError(
            f"command failed{suffix}: {args[0]} exited with {returncode}: {stderr[-500:]}",
            exit_code=returncode,
        )
    return result


def _decode_timeout_stream(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def executable_exists(name: str) -> bool:
    if os.path.sep in name:
        return Path(name).is_file() and os.access(name, os.X_OK)
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return True
    return False


def chunked_file_fingerprint(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> dict[str, Any]:
    """Hash the full file while keeping memory bounded.

    The result calls out that this is a complete SHA-256, not a sampled hash.
    """
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while block := handle.read(chunk_size):
            digest.update(block)
            size += len(block)
    stat = path.stat()
    return {
        "algorithm": "sha256",
        "sha256": digest.hexdigest(),
        "size_bytes": size,
        "mtime_ns": stat.st_mtime_ns,
    }


def redact_mapping(values: Mapping[str, str]) -> dict[str, str]:
    sensitive = ("TOKEN", "PASSWORD", "SECRET", "KEY", "CREDENTIAL")
    return {
        key: ("<redacted>" if any(marker in key.upper() for marker in sensitive) else value)
        for key, value in values.items()
    }


def bounded_text(text: str, *, maximum: int = 2_000_000) -> str:
    if maximum < 0:
        raise ValueError("maximum cannot be negative")
    if len(text) <= maximum:
        return text
    marker = "\n...<truncated>...\n"
    if maximum <= len(marker):
        return marker[:maximum]
    available = maximum - len(marker)
    head = (available + 1) // 2
    tail = available - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def _write_all(descriptor: int, data: bytes) -> None:
    remaining = memoryview(data)
    while remaining:
        written = os.write(descriptor, remaining)
        if written <= 0:
            raise OSError("write returned no progress")
        remaining = remaining[written:]


def _fsync_directory(directory: Path) -> None:
    # Windows cannot open directories through ``os.open`` for fsync.  Production
    # runs are Linux-only, but this keeps persistence/recovery tests portable while
    # retaining the durable directory sync on supported hosts.
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
