from __future__ import annotations

import os
import shutil
import tempfile
import threading
import urllib.parse
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from ..errors import DiscoveryError
from ..util import chunked_file_fingerprint


def prepare_benchy_dataset(
    source: str,
    destination: Path,
    *,
    maximum_bytes: int,
    timeout_seconds: int = 120,
) -> dict[str, Any]:
    """Fetch once before timed work and fingerprint the immutable local copy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    parsed = urllib.parse.urlsplit(source)
    if parsed.scheme in {"http", "https"}:
        request = urllib.request.Request(source, headers={"User-Agent": "llama-autotune/0.1"})
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                declared = response.headers.get("Content-Length")
                if declared and int(declared) > maximum_bytes:
                    raise DiscoveryError("benchmark dataset exceeds configured size limit")
                data = response.read(maximum_bytes + 1)
        except (OSError, ValueError) as exc:
            raise DiscoveryError(f"cannot pre-download benchmark dataset: {exc}") from exc
        if len(data) > maximum_bytes:
            raise DiscoveryError("benchmark dataset exceeds configured size limit")
        fd, temporary = tempfile.mkstemp(prefix=".dataset.", dir=destination.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
    else:
        local = Path(source).expanduser().resolve()
        if not local.is_file():
            raise DiscoveryError("benchmark.book_url must be HTTP(S) or an existing local file")
        if local.stat().st_size > maximum_bytes:
            raise DiscoveryError("benchmark dataset exceeds configured size limit")
        shutil.copy2(local, destination)
    return {
        "source": source,
        "local_path": str(destination.resolve()),
        "fingerprint": chunked_file_fingerprint(destination),
    }


class DatasetServer:
    def __init__(self, dataset: Path) -> None:
        if not dataset.is_file():
            raise DiscoveryError(f"prepared dataset is missing: {dataset}")
        handler = partial(_QuietHandler, directory=str(dataset.parent))
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.filename = dataset.name

    @property
    def url(self) -> str:
        address = self.server.server_address
        raw_host, port = address[0], address[1]
        host = raw_host.decode() if isinstance(raw_host, bytes) else str(raw_host)
        return f"http://{host}:{port}/{urllib.parse.quote(self.filename)}"

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.server.shutdown()
        self.thread.join(5)
        self.server.server_close()

    def __enter__(self) -> DatasetServer:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass
