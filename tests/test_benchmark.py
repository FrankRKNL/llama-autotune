from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from llama_autotune.benchmark.benchy_adapter import (
    BenchyAdapter,
    BenchyCapabilities,
    _process_failure_output,
    parse_benchy_report,
)
from llama_autotune.config.schema import BenchmarkSettings
from llama_autotune.errors import BenchmarkError
from llama_autotune.types import CommandResult, Fidelity, Workload


class BenchmarkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flags = frozenset(
            {
                "--base-url",
                "--model",
                "--served-model-name",
                "--pp",
                "--tg",
                "--runs",
                "--warmup-runs",
                "--concurrency",
                "--latency-mode",
                "--format",
                "--save-result",
                "--exit-on-first-fail",
                "--save-total-throughput-timeseries",
                "--emit-progress",
                "--no-cache",
                "--book-url",
            }
        )
        self.workload = Workload("chat", 1024, 128, 1.0, Fidelity.SMOKE, "english")

    def test_command_explicitly_sets_concurrency_one(self) -> None:
        adapter = BenchyAdapter(
            BenchmarkSettings(),
            BenchyCapabilities("benchy", "1.0", "", self.flags),
        )
        with tempfile.TemporaryDirectory() as temporary:
            args = adapter.build_command(
                endpoint="http://127.0.0.1:18000",
                model="model",
                workload=self.workload,
                prompt_tokens=1024,
                runs=3,
                artifact_dir=Path(temporary),
            )
        self.assertEqual(args[args.index("--concurrency") + 1], "1")
        self.assertEqual(args[args.index("--format") + 1], "json")

    def test_v040_request_contract_exposes_all_inference_legs(self) -> None:
        flags = BenchyAdapter.REQUIRED_FLAGS | {
            "--no-warmup",
            "--latency-mode",
            "--skip-coherence",
            "--no-adapt-prompt",
        }
        adapter = BenchyAdapter(
            BenchmarkSettings(
                latency_mode="generation",
                warmup_runs=1,
                coherence_test=True,
            ),
            BenchyCapabilities("benchy", "0.4.0", "", frozenset(flags)),
        )
        sequence = adapter.protocol_request_sequence(tokenizer_available=True)
        self.assertEqual(sequence.main_warmup_runs, 1)
        self.assertEqual(
            sequence.required_prompt_token_keys,
            (
                "benchy.calibration.user",
                "benchy.calibration.context",
                "benchy.coherence",
                "benchy.latency.generation",
            ),
        )
        latency = sequence.request_specs[-1]
        self.assertEqual(latency.request_count, 3)
        self.assertEqual(latency.generation_tokens, 1)
        with self.assertRaisesRegex(ValueError, "benchy.coherence"):
            sequence.resolve(
                {
                    "benchy.calibration.user": 12,
                    "benchy.calibration.context": 18,
                }
            )
        contract = sequence.resolve(
            {
                "benchy.calibration.user": 12,
                "benchy.calibration.context": 18,
                "benchy.coherence": 15,
                "benchy.latency.generation": 3,
            },
            cache_prefill_probe_tokens=1,
        )
        self.assertEqual(contract.per_invocation_tokens, 13 + 19 + 115 + 12)
        self.assertEqual(contract.per_workload_tokens, 0)

    def test_v040_zero_main_warmups_uses_no_warmup_but_keeps_calibration(self) -> None:
        flags = BenchyAdapter.REQUIRED_FLAGS | {
            "--no-warmup",
            "--latency-mode",
            "--skip-coherence",
            "--no-adapt-prompt",
        }
        adapter = BenchyAdapter(
            BenchmarkSettings(
                latency_mode="none",
                warmup_runs=0,
                coherence_test=False,
            ),
            BenchyCapabilities("benchy", "0.4.0", "", frozenset(flags)),
        )
        with tempfile.TemporaryDirectory() as temporary:
            command = adapter.build_command(
                endpoint="http://127.0.0.1:18000",
                model="model",
                workload=self.workload,
                prompt_tokens=1024,
                runs=1,
                artifact_dir=Path(temporary),
            )
        self.assertIn("--no-warmup", command)
        sequence = adapter.protocol_request_sequence(tokenizer_available=True)
        self.assertEqual(sequence.main_warmup_runs, 0)
        # llama-benchy 0.4.0 forces calibration while adapt_prompt remains enabled.
        self.assertEqual(
            sequence.required_prompt_token_keys,
            ("benchy.calibration.user", "benchy.calibration.context"),
        )

    def test_v040_rejects_unrepresentable_multiple_main_warmups(self) -> None:
        flags = BenchyAdapter.REQUIRED_FLAGS | {"--no-warmup"}
        adapter = BenchyAdapter(
            BenchmarkSettings(warmup_runs=2),
            BenchyCapabilities("benchy", "0.4.0", "", frozenset(flags)),
        )
        with (
            tempfile.TemporaryDirectory() as temporary,
            self.assertRaisesRegex(BenchmarkError, "values 0 or 1"),
        ):
            adapter.build_command(
                endpoint="http://127.0.0.1:18000",
                model="model",
                workload=self.workload,
                prompt_tokens=1024,
                runs=1,
                artifact_dir=Path(temporary),
            )

    def test_parser_uses_per_request_metrics(self) -> None:
        report = {
            "benchmarks": [
                {
                    "concurrency": 1,
                    "context_size": 0,
                    "prompt_size": 1024,
                    "response_size": 128,
                    "is_context_prefill_phase": False,
                    "pp_req_throughput": {"mean": 1000, "std": 1, "values": [999, 1001]},
                    "tg_req_throughput": {"mean": 50, "std": 1, "values": [49, 51]},
                    "ttfr": {"mean": 25, "std": 1, "values": [24, 26]},
                    "e2e_ttft": {"mean": 30, "std": 1, "values": [29, 31]},
                }
            ]
        }
        metric = parse_benchy_report(report, self.workload, expected_concurrency=1)
        self.assertEqual(metric.prompt_tps, 1000)
        self.assertEqual(metric.generation_tps, 50)
        self.assertTrue(metric.correctness_passed)

    def test_parser_rejects_wrong_concurrency(self) -> None:
        with self.assertRaises(BenchmarkError):
            parse_benchy_report(
                {"benchmarks": [{"concurrency": 2}]},
                self.workload,
                expected_concurrency=1,
            )

    def test_parser_marks_failed_matching_row_incorrect(self) -> None:
        report = {
            "benchmarks": [
                {
                    "concurrency": 1,
                    "context_size": 0,
                    "prompt_size": 1024,
                    "response_size": 128,
                    "is_context_prefill_phase": False,
                    "error": "server disconnected",
                }
            ]
        }
        metric = parse_benchy_report(report, self.workload, expected_concurrency=1)
        self.assertFalse(metric.correctness_passed)
        self.assertIn("did not complete", metric.correctness_failure_reason or "")

    @unittest.skipIf(
        os.name == "nt", "shebang-driven fake executables require a POSIX host"
    )
    def test_inspect_accepts_changed_help_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "llama-benchy"
            executable.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "if '--version' in sys.argv:\n"
                "    print('custom-build 0.4.0+commit.abc')\n"
                "else:\n"
                "    print('FLAGS: --base-url=<url>, --model MODEL')\n"
                "    print('  --pp N --tg N --runs N --concurrency N')\n"
                "    print('  --save-result=PATH --format=json --book-url URL')\n",
                encoding="utf-8",
            )
            executable.chmod(0o700)
            capabilities = BenchyAdapter.inspect(str(executable))
        self.assertIn("--concurrency", capabilities.flags)
        self.assertIn("0.4.0+commit.abc", capabilities.version)

    def test_missing_executable_has_clear_error(self) -> None:
        with self.assertRaisesRegex(BenchmarkError, "was not found"):
            BenchyAdapter.inspect("llama-benchy-definitely-missing")

    def test_failure_diagnostics_include_stdout_and_empty_stderr(self) -> None:
        rendered = _process_failure_output(
            CommandResult(
                args=("llama-benchy",),
                returncode=1,
                stdout="Server disconnected\nConnection reset by peer",
                stderr="",
                started_at="start",
                ended_at="end",
                duration_seconds=1.0,
                timed_out=False,
            )
        )
        self.assertIn("--- stdout ---", rendered)
        self.assertIn("Server disconnected", rendered)
        self.assertIn("--- stderr ---\n<empty>", rendered)


if __name__ == "__main__":
    unittest.main()
