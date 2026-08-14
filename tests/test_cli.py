from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

from llama_autotune.cli import build_parser, main


class CliTests(unittest.TestCase):
    def test_tokenizer_confirmation_flag_is_available_for_optimize_and_resume(self) -> None:
        parser = build_parser()
        optimize = parser.parse_args(
            [
                "optimize",
                "--study-dir",
                "/unused",
                "--phase",
                "standard",
                "--confirm-tokenizer-library-change",
            ]
        )
        resume = parser.parse_args(
            [
                "resume",
                "--study-dir",
                "/unused",
                "--confirm-tokenizer-library-change",
            ]
        )
        self.assertTrue(optimize.confirm_tokenizer_library_change)
        self.assertTrue(resume.confirm_tokenizer_library_change)

    def test_doctor_returns_nonzero_when_a_prerequisite_fails(self) -> None:
        output = io.StringIO()
        with (
            patch("llama_autotune.cli.dispatch", return_value={"ok": False}),
            contextlib.redirect_stdout(output),
        ):
            result = main(["--json", "doctor"])
        self.assertEqual(result, 1)
        self.assertIn('"ok": false', output.getvalue())

    def test_optimize_returns_nonzero_when_phase_has_only_failed_trials(self) -> None:
        output = io.StringIO()
        result_payload = {
            "phase_outcome": {
                "ok": False,
                "successful_trials": 0,
                "failed_trials": 1,
                "trial_status_counts": {"correctness_failure": 1},
            }
        }
        with (
            patch("llama_autotune.cli.dispatch", return_value=result_payload),
            contextlib.redirect_stdout(output),
        ):
            result = main(
                [
                    "--json",
                    "optimize",
                    "--study-dir",
                    "/unused",
                    "--phase",
                    "smoke",
                ]
            )
        self.assertEqual(result, 1)
        self.assertIn('"correctness_failure": 1', output.getvalue())

    def test_optimize_returns_zero_when_phase_has_a_successful_trial(self) -> None:
        result_payload = {
            "phase_outcome": {
                "ok": True,
                "successful_trials": 1,
                "failed_trials": 1,
            }
        }
        with patch("llama_autotune.cli.dispatch", return_value=result_payload):
            result = main(
                [
                    "--json",
                    "optimize",
                    "--study-dir",
                    "/unused",
                    "--phase",
                    "quick",
                ]
            )
        self.assertEqual(result, 0)


if __name__ == "__main__":
    unittest.main()
