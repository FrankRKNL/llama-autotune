from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from helpers import capabilities, make_config

from llama_autotune.errors import CleanupError, CommandError
from llama_autotune.runtime.docker_runner import DockerClient, DockerTrial
from llama_autotune.runtime.ports import PortReservation
from llama_autotune.search_space.schema import SearchSpace
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, CommandResult, ProposalReason


def _result(
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    timed_out: bool = False,
) -> CommandResult:
    return CommandResult(
        args=("docker",),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        started_at="start",
        ended_at="end",
        duration_seconds=0.0,
        timed_out=timed_out,
    )


class InspectResultDockerClient(DockerClient):
    def __init__(self, result: CommandResult) -> None:
        self.result = result

    def command(
        self, args: list[str], *, timeout: float = 120, check: bool = False
    ) -> CommandResult:
        self.args = args
        return self.result


class AmbiguousRunDockerClient(DockerClient):
    container_id = "c" * 64

    def __init__(
        self,
        *,
        owned: bool = True,
        run_result: CommandResult | None = None,
    ) -> None:
        self.owned = owned
        self.run_result = run_result or _result(
            returncode=124,
            stderr="deadline exceeded",
            timed_out=True,
        )
        self.removed = False
        self.inspected_references: list[str] = []
        self.cleanup_calls: list[tuple[str, str, str, int]] = []

    def command(
        self, args: list[str], *, timeout: float = 120, check: bool = False
    ) -> CommandResult:
        if args[0] != "run":
            raise AssertionError(f"unexpected Docker command: {args}")
        return self.run_result

    def inspect(self, container_id: str):
        self.inspected_references.append(container_id)
        if self.removed:
            return None
        study_id = "test-study" if self.owned else "someone-else"
        return {
            "Id": self.container_id,
            "Config": {
                "Labels": {
                    "ai.llama-autotune.managed": "true",
                    "ai.llama-autotune.study": study_id,
                    "ai.llama-autotune.trial": "1",
                }
            },
        }

    def stop_and_remove(
        self,
        container_id: str,
        *,
        study_id: str,
        trial_id: str,
        grace_seconds: int,
    ) -> None:
        self.cleanup_calls.append((container_id, study_id, trial_id, grace_seconds))
        self.removed = True


class FailingInspectionDockerClient(DockerClient):
    def inspect(self, container_id: str):
        raise CommandError("docker daemon is unavailable", exit_code=1)


def _make_trial(root: Path, client: DockerClient) -> DockerTrial:
    model = root / "model.gguf"
    model.touch()
    return DockerTrial(
        client=client,
        config=make_config(model),
        capabilities=capabilities(),
        search_space=SearchSpace(parameters=()),
        study_id="test-study",
        trial_id="1",
        candidate=Candidate({}, ProposalReason.BASELINE),
        reservation=PortReservation(18000, root / "18000.reserved"),
        artifact_dir=root / "trial",
    )


class FakeDockerClient(DockerClient):
    def __init__(self, inspected):
        self.inspected = inspected
        self.commands: list[list[str]] = []

    def inspect(self, container_id: str):
        return self.inspected

    def command(self, args: list[str], *, timeout: float = 120, check: bool = False):
        self.commands.append(args)
        raise AssertionError("no mutation should occur in this test")


class RecoverableDockerClient(DockerClient):
    container_id = "a" * 64

    def __init__(self) -> None:
        self.removed = False

    def list_owned(self, study_id: str) -> list[str]:
        self.study_id = study_id
        return [] if self.removed else [self.container_id]

    def inspect(self, container_id: str):
        if self.removed:
            return None
        return {
            "Id": container_id,
            "Config": {
                "Labels": {
                    "ai.llama-autotune.managed": "true",
                    "ai.llama-autotune.study": self.study_id,
                    "ai.llama-autotune.trial": "7-restart",
                }
            },
        }

    def logs(self, container_id: str) -> str:
        return f"orphan logs for {container_id}\n"

    def stop_and_remove(
        self,
        container_id: str,
        *,
        study_id: str,
        trial_id: str,
        grace_seconds: int,
    ) -> None:
        self.assertions = (container_id, study_id, trial_id, grace_seconds)
        self.removed = True


class DisappearingDockerClient(DockerClient):
    container_id = "b" * 64

    def __init__(self) -> None:
        self.disappeared = False
        self.commands: list[list[str]] = []

    def inspect(self, container_id: str):
        if self.disappeared:
            return None
        return {
            "Id": container_id,
            "Config": {
                "Labels": {
                    "ai.llama-autotune.managed": "true",
                    "ai.llama-autotune.study": "study",
                    "ai.llama-autotune.trial": "1",
                }
            },
        }

    def command(self, args: list[str], *, timeout: float = 120, check: bool = False):
        self.commands.append(args)
        if args[0] == "stop":
            self.disappeared = True
            return CommandResult(
                args=tuple(args),
                returncode=1,
                stdout="",
                stderr="No such container",
                started_at="start",
                ended_at="end",
                duration_seconds=0.0,
            )
        raise AssertionError(f"unexpected Docker mutation: {args}")


class DockerSafetyTests(unittest.TestCase):
    def test_inspect_distinguishes_not_found_from_docker_failures(self) -> None:
        missing = InspectResultDockerClient(
            _result(returncode=1, stderr="Error: No such object: missing")
        )
        self.assertIsNone(missing.inspect("missing"))

        failures = (
            _result(
                returncode=1,
                stderr="Cannot connect to the Docker daemon at unix:///var/run/docker.sock",
            ),
            _result(
                returncode=124,
                stderr="Error: No such object: maybe",
                timed_out=True,
            ),
            _result(returncode=1, stderr="Error: No such object: another-container"),
            _result(stdout="not-json"),
            _result(stdout="[]"),
        )
        for result in failures:
            with self.subTest(result=result), self.assertRaises(CommandError):
                InspectResultDockerClient(result).inspect("container")

    def test_cleanup_does_not_report_success_when_inspection_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            trial = _make_trial(Path(temporary), FailingInspectionDockerClient())
            trial.container_id = "a" * 64
            with (
                patch(
                    "llama_autotune.runtime.docker_runner.port_is_available",
                    return_value=True,
                ),
                self.assertRaises(CleanupError),
            ):
                trial.cleanup()

            cleanup = json.loads((trial.artifact_dir / "cleanup.json").read_text())
            self.assertEqual(cleanup["state"], "cleanup-failed")
            self.assertFalse(cleanup["container_removed"])
            self.assertTrue(cleanup["port_released"])
            self.assertIn("docker daemon is unavailable", cleanup["error"])

    def test_ambiguous_docker_run_recovers_and_removes_exact_owned_container(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = AmbiguousRunDockerClient()
            trial = _make_trial(Path(temporary), client)

            with self.assertRaises(CommandError) as caught:
                trial.start()

            self.assertIn("timed out", str(caught.exception))
            self.assertTrue(client.removed)
            self.assertEqual(trial.container_id, client.container_id)
            self.assertEqual(
                client.cleanup_calls,
                [(client.container_id, "test-study", "1", 30)],
            )
            self.assertEqual(
                client.inspected_references[0],
                "llama-autotune-test-study-trial-1",
            )
            recovery = json.loads(
                (trial.artifact_dir / "docker-ambiguous-start-recovery.json").read_text()
            )
            self.assertTrue(recovery["container_removed"])
            self.assertEqual(recovery["container_id"], client.container_id)

    def test_ambiguous_docker_run_never_removes_wrongly_owned_name(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = AmbiguousRunDockerClient(owned=False)
            trial = _make_trial(Path(temporary), client)

            with self.assertRaises(CommandError) as caught:
                trial.start()

            self.assertFalse(client.removed)
            self.assertEqual(client.cleanup_calls, [])
            self.assertTrue(
                any("exact ownership labels" in note for note in caught.exception.__notes__)
            )

    def test_nonzero_docker_run_also_recovers_created_owned_container(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            client = AmbiguousRunDockerClient(
                run_result=_result(returncode=1, stderr="daemon reported a late failure")
            )
            trial = _make_trial(Path(temporary), client)

            with self.assertRaises(CommandError):
                trial.start()

            self.assertTrue(client.removed)
            self.assertEqual(trial.container_id, client.container_id)
            self.assertEqual(len(client.cleanup_calls), 1)

    def test_exited_container_is_reported_with_real_exit_code(self) -> None:
        trial = DockerTrial.__new__(DockerTrial)
        trial.container_id = "a" * 64
        trial.client = FakeDockerClient(
            {
                "Id": trial.container_id,
                "State": {"Running": False, "ExitCode": 139, "OOMKilled": False},
            }
        )
        with self.assertRaises(CommandError) as caught:
            trial.assert_running()
        self.assertEqual(caught.exception.exit_code, 139)

    def test_cleanup_refuses_name_only_or_wrong_labels(self) -> None:
        client = FakeDockerClient(
            {
                "Id": "abc123",
                "Config": {
                    "Labels": {
                        "ai.llama-autotune.managed": "true",
                        "ai.llama-autotune.study": "another-study",
                        "ai.llama-autotune.trial": "1",
                    }
                },
            }
        )
        with self.assertRaises(CleanupError):
            client.stop_and_remove(
                "abc123",
                study_id="study",
                trial_id="1",
                grace_seconds=1,
            )
        self.assertEqual(client.commands, [])

    def test_cleanup_accepts_container_disappearing_during_stop(self) -> None:
        client = DisappearingDockerClient()
        client.stop_and_remove(
            client.container_id,
            study_id="study",
            trial_id="1",
            grace_seconds=1,
        )
        self.assertEqual([command[0] for command in client.commands], ["stop"])

    def test_resume_recovers_only_owned_orphan_and_preserves_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.gguf"
            model.touch()
            runner = StudyRunner.__new__(StudyRunner)
            runner.config = make_config(model)
            runner.paths = StudyPaths(root / "study")
            runner.study_id = "test-study"
            client = RecoverableDockerClient()
            runner.docker = client

            self.assertEqual(runner._recover_owned_containers(), 1)
            self.assertTrue(client.removed)
            recovery = runner.paths.trials / "trial-000007" / "recovery"
            self.assertTrue(
                (recovery / f"orphan-container-inspect-{client.container_id[:12]}.json").is_file()
            )
            self.assertTrue((recovery / f"orphan-server-{client.container_id[:12]}.log").is_file())
            self.assertTrue(
                (recovery / f"orphan-cleanup-{client.container_id[:12]}.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
