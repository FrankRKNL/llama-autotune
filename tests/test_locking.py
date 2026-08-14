from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from llama_autotune.errors import AutotuneError
from llama_autotune.util import exclusive_file_lock


class LockingTests(unittest.TestCase):
    def test_exclusive_study_lock_refuses_a_second_writer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            lock = Path(temporary) / "optimize.lock"
            with (
                exclusive_file_lock(lock, purpose="first optimizer"),
                self.assertRaisesRegex(AutotuneError, "already active"),
                exclusive_file_lock(lock, purpose="second optimizer"),
            ):
                self.fail("second writer acquired the same study lock")
            with exclusive_file_lock(lock, purpose="resumed optimizer"):
                self.assertTrue(lock.is_file())


if __name__ == "__main__":
    unittest.main()
