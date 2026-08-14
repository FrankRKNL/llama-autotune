from __future__ import annotations

import tempfile
import unittest
import urllib.request
from pathlib import Path

from llama_autotune.benchmark.datasets import DatasetServer, prepare_benchy_dataset
from llama_autotune.errors import DiscoveryError


class DatasetTests(unittest.TestCase):
    def test_local_dataset_is_copied_fingerprinted_and_served(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.txt"
            source.write_text("A stable natural-language benchmark corpus.\n", encoding="utf-8")
            destination = root / "prepared" / "book.txt"
            result = prepare_benchy_dataset(str(source), destination, maximum_bytes=1024)
            self.assertEqual(len(result["fingerprint"]["sha256"]), 64)
            with (
                DatasetServer(destination) as server,
                urllib.request.urlopen(server.url, timeout=2) as response,
            ):
                self.assertEqual(response.read(), source.read_bytes())

    def test_rejects_oversized_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "large.txt"
            source.write_bytes(b"x" * 2048)
            with self.assertRaises(DiscoveryError):
                prepare_benchy_dataset(str(source), root / "copy.txt", maximum_bytes=1024)


if __name__ == "__main__":
    unittest.main()
