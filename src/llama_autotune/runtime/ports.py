from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from pathlib import Path

from .. import _filelock
from ..errors import AutotuneError


@dataclass
class PortReservation:
    port: int
    marker: Path
    _released: bool = False

    def release(self) -> None:
        if not self._released:
            self.marker.unlink(missing_ok=True)
            self._released = True

    def __enter__(self) -> PortReservation:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class PortAllocator:
    """Cross-process reservation plus OS bind probe.

    The reservation marker remains for the complete trial. A short flock makes
    selection atomic without holding a socket that would conflict with Docker.
    """

    def __init__(self, directory: Path, start: int, end: int, bind_host: str) -> None:
        self.directory = directory
        self.start = start
        self.end = end
        self.bind_host = bind_host

    def reserve(self) -> PortReservation:
        self.directory.mkdir(parents=True, exist_ok=True)
        lock_path = self.directory / ".allocation.lock"
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _filelock.ensure_lock_byte(descriptor)
            _filelock.lock_exclusive(descriptor)
            self._clear_stale_markers()
            for port in range(self.start, self.end + 1):
                marker = self.directory / f"{port}.reserved"
                try:
                    marker_fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    continue
                try:
                    os.write(marker_fd, f"{os.getpid()}\n".encode())
                finally:
                    os.close(marker_fd)
                if port_is_available(self.bind_host, port):
                    return PortReservation(port, marker)
                marker.unlink(missing_ok=True)
        finally:
            _filelock.unlock(descriptor)
            os.close(descriptor)
        raise AutotuneError(f"no free port in {self.start}-{self.end}")

    def _clear_stale_markers(self) -> None:
        for marker in self.directory.glob("*.reserved"):
            try:
                pid = int(marker.read_text().strip())
                os.kill(pid, 0)
            except ProcessLookupError:
                marker.unlink(missing_ok=True)
            except (OSError, ValueError):
                continue


def port_is_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True
