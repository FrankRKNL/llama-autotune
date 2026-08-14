"""Portable exclusive file locking.

Production hosts use POSIX ``flock``.  The ``msvcrt`` byte-range fallback keeps
the test suite and development workflows runnable on Windows with the same
non-blocking exclusive semantics.  Locking always targets the first file byte,
so callers must hold the same stable inode for the whole critical section.
"""

from __future__ import annotations

import os

try:
    import fcntl as _fcntl
except ModuleNotFoundError:  # pragma: no cover - platform dependent
    _fcntl = None

HAVE_FLOCK = _fcntl is not None

# Windows byte-range locking forbids reading the locked region from other
# handles, so the owner payload is stored after the sentinel lock byte there.
# POSIX ``flock`` places no such restriction and keeps the payload at offset 0.
_PAYLOAD_OFFSET = 0 if HAVE_FLOCK else 1


def ensure_lock_byte(descriptor: int) -> None:
    """Guarantee a lockable byte exists without clobbering file content.

    ``msvcrt.locking`` cannot lock an empty file; ``flock`` does not care.
    """
    if HAVE_FLOCK:
        return
    size = os.fstat(descriptor).st_size
    if size == 0:
        os.write(descriptor, b"\0")
    os.lseek(descriptor, 0, os.SEEK_SET)


def lock_exclusive_nonblocking(descriptor: int) -> None:
    """Acquire an exclusive lock or raise ``BlockingIOError`` immediately."""
    if HAVE_FLOCK:
        _fcntl.flock(descriptor, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        return
    import msvcrt

    os.lseek(descriptor, 0, os.SEEK_SET)
    try:
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    except BlockingIOError:
        raise
    except PermissionError as exc:
        # Windows reports a contended byte-range lock as EACCES.
        raise BlockingIOError(exc.errno, str(exc)) from exc
    except OSError as exc:
        raise BlockingIOError(exc.errno, str(exc)) from exc


def lock_exclusive(descriptor: int) -> None:
    """Acquire an exclusive lock, waiting while the holder keeps it."""
    if HAVE_FLOCK:
        _fcntl.flock(descriptor, _fcntl.LOCK_EX)
        return
    import msvcrt

    os.lseek(descriptor, 0, os.SEEK_SET)
    msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)


def unlock(descriptor: int) -> None:
    if HAVE_FLOCK:
        _fcntl.flock(descriptor, _fcntl.LOCK_UN)
        return
    import msvcrt

    os.lseek(descriptor, 0, os.SEEK_SET)
    try:
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def write_owner_payload(descriptor: int, text: str) -> None:
    """Persist the lock-holder description while keeping the lock valid."""
    if HAVE_FLOCK:
        os.ftruncate(descriptor, 0)
    else:
        # Retain the sentinel byte that carries the byte-range lock.
        os.ftruncate(descriptor, 1)
    os.lseek(descriptor, _PAYLOAD_OFFSET, os.SEEK_SET)
    os.write(descriptor, (text + "\n").encode("utf-8"))
    os.fsync(descriptor)


def read_owner_payload(descriptor: int, *, limit: int = 4096) -> str:
    """Best-effort read of the lock-holder description from a contended lock."""
    try:
        os.lseek(descriptor, _PAYLOAD_OFFSET, os.SEEK_SET)
        raw = os.read(descriptor, limit)
    except OSError:
        return ""
    return raw.decode("utf-8", "replace").strip()
