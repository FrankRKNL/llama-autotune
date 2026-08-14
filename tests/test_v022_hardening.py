from __future__ import annotations

import copy
import shutil
import tempfile
from collections import UserDict
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from helpers import config_mapping, make_config, fixture_path

from llama_autotune.benchmark.benchy_adapter import (
    BenchyAdapter,
    benchmark_client_capability_model,
)
from llama_autotune.config.schema import StudyConfig
from llama_autotune.discovery.tokenizer import (
    _normalize_chat_template_token_ids,
    _prepare_atomic_snapshot,
    _recover_incomplete_snapshots,
    resolve_tokenizer_snapshot,
    verify_tokenizer_manifest,
)
from llama_autotune.errors import CorrectnessError, DiscoveryError, EnvironmentChanged
from llama_autotune.optimizer.schedule import (
    build_candidate_schedule,
    build_confirmation_schedule,
    validate_schedule,
)
from llama_autotune.optimizer.sentinel import (
    assess_memory_boundary,
    decide_long_context_sentinel,
)
from llama_autotune.phases import PhaseName
from llama_autotune.simulator.harness import run_simulation
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.telemetry.sampler import summarize_execution_telemetry
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    Workload,
    WorkloadMetrics,
)
from llama_autotune.util import append_jsonl, bounded_text, canonical_json
from llama_autotune.validation.stress import assess_stress_samples


def _self_test(token: int = 7) -> dict[str, object]:
    return {
        "inputs": ["llama-autotune deterministic tokenizer self-test"],
        "token_ids": [[token, 8, 9]],
        "decoded_output": ["deterministic"],
        "special_token_behavior": {"bos": 1, "eos": 2},
        "metadata": {"name_or_path": "snapshot", "vocab_size": 100},
    }


def _tokenizer_source(root: Path) -> Path:
    source = root / "tokenizer-source"
    source.mkdir()
    (source / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
    (source / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return source


def test_chat_template_batch_encoding_is_normalized_to_token_ids() -> None:
    encoded = UserDict({"input_ids": [[11, 12, 13]], "attention_mask": [[1, 1, 1]]})
    assert _normalize_chat_template_token_ids(encoded) == [11, 12, 13]


def test_chat_template_malformed_encoding_is_rejected() -> None:
    with pytest.raises(DiscoveryError, match="malformed token ids"):
        _normalize_chat_template_token_ids(UserDict({"attention_mask": [[1]]}))


def test_bounded_text_never_exceeds_requested_limit() -> None:
    value = "abcdefghijklmnopqrstuvwxyz" * 10
    for maximum in (0, 5, 20, 21, 64):
        assert len(bounded_text(value, maximum=maximum)) <= maximum


def _tokenizer_policy(root: Path) -> dict[str, object]:
    source = _tokenizer_source(root)
    mapping = config_mapping(fixture_path("/tmp/model.gguf"))
    mapping["tokenizer"] = {"source": "local", "path": str(source)}
    with (
        patch(
            "llama_autotune.discovery.tokenizer._load_and_self_test",
            return_value=_self_test(),
        ),
        patch(
            "llama_autotune.discovery.tokenizer._distribution_version",
            return_value="1.0",
        ),
    ):
        return resolve_tokenizer_snapshot(
            StudyConfig.from_mapping(mapping),
            root / "cache",
        )


def test_tokenizer_resume_same_files_libraries_and_self_test() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        policy = _tokenizer_policy(Path(temporary))
        with (
            patch(
                "llama_autotune.discovery.tokenizer._load_and_self_test",
                return_value=_self_test(),
            ),
            patch(
                "llama_autotune.discovery.tokenizer._distribution_version",
                return_value="1.0",
            ),
        ):
            result = verify_tokenizer_manifest(policy)
        assert result["compatibility"] == "fully compatible"
        assert result["self_test_verified"]
        assert result["offline"]


def test_tokenizer_library_change_requires_confirmation_but_can_be_accepted() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        policy = _tokenizer_policy(Path(temporary))
        with (
            patch(
                "llama_autotune.discovery.tokenizer._load_and_self_test",
                return_value=_self_test(),
            ),
            patch(
                "llama_autotune.discovery.tokenizer._distribution_version",
                return_value="2.0",
            ),
        ):
            with pytest.raises(EnvironmentChanged, match="explicit compatibility"):
                verify_tokenizer_manifest(policy)
            result = verify_tokenizer_manifest(
                policy,
                allow_library_version_change_with_identical_self_test=True,
            )
        assert result["compatibility"] == "requires confirmation"
        assert result["changed_libraries"]


def test_tokenizer_changed_ids_and_trust_option_are_incompatible() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        policy = _tokenizer_policy(Path(temporary))
        with (
            patch(
                "llama_autotune.discovery.tokenizer._load_and_self_test",
                return_value=_self_test(99),
            ),
            patch(
                "llama_autotune.discovery.tokenizer._distribution_version",
                return_value="1.0",
            ),
            pytest.raises(EnvironmentChanged, match="token IDs"),
        ):
            verify_tokenizer_manifest(policy)
        changed = copy.deepcopy(policy)
        changed["manifest"]["loading_options"]["trust_remote_code"] = True
        with pytest.raises(EnvironmentChanged, match="fingerprint"):
            verify_tokenizer_manifest(changed)


def test_atomic_snapshot_interruption_and_temporary_recovery() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        destination = root / "cache"
        destination.mkdir()
        final = destination / "final"

        def interrupted(path: Path) -> None:
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("interrupted")

        with pytest.raises(RuntimeError, match="interrupted"):
            _prepare_atomic_snapshot(
                destination,
                final,
                interrupted,
                trust_remote_code=False,
            )
        assert not final.exists()
        assert not list(destination.glob(".snapshot-tmp-*"))
        incomplete = destination / ".snapshot-tmp-orphan"
        incomplete.mkdir()
        _recover_incomplete_snapshots(destination)
        assert not incomplete.exists()


def test_partial_final_snapshot_is_quarantined_and_never_reused() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)
        final = destination / "final"
        final.mkdir()
        (final / "tokenizer.json").write_text("partial", encoding="utf-8")

        def populate(path: Path) -> None:
            (path / "tokenizer.json").write_text("complete", encoding="utf-8")

        with patch(
            "llama_autotune.discovery.tokenizer._load_and_self_test",
            return_value=_self_test(),
        ):
            resolved = _prepare_atomic_snapshot(
                destination,
                final,
                populate,
                trust_remote_code=False,
            )
        assert (resolved / ".llama-autotune-complete.json").is_file()
        assert (resolved / "tokenizer.json").read_text() == "complete"
        assert list(destination.glob(".incomplete-final-*"))


def test_schedule_is_seeded_stable_interleaved_and_order_independent() -> None:
    missing = {"workload-b": [0, 1], "workload-a": [0, 1]}
    first = build_candidate_schedule(
        candidate_fingerprint="candidate",
        trial_id=4,
        workload_missing_indices=missing,
        seed=123,
        schedule_reason="optimizer-trial",
    )
    second = build_candidate_schedule(
        candidate_fingerprint="candidate",
        trial_id=4,
        workload_missing_indices=dict(reversed(list(missing.items()))),
        seed=123,
        schedule_reason="optimizer-trial",
    )
    different = build_candidate_schedule(
        candidate_fingerprint="candidate",
        trial_id=4,
        workload_missing_indices=missing,
        seed=999,
        schedule_reason="optimizer-trial",
    )
    assert first == second
    assert first != different
    assert [row.randomization_block for row in first] == [0, 0, 1, 1]


def test_confirmation_schedule_balances_anchor_and_candidates() -> None:
    schedule = build_confirmation_schedule(
        candidates={
            "baseline": {"long": [0, 1], "short": [0, 1]},
            "candidate-a": {"long": [0, 1], "short": [0, 1]},
            "candidate-b": {"long": [0, 1], "short": [0, 1]},
        },
        seed=42,
        anchor_candidate_fingerprint="baseline",
    )
    assert {row.randomization_block for row in schedule} == {0, 1}
    assert sum(row.schedule_reason == "baseline-anchor" for row in schedule) == 4
    for block in (0, 1):
        candidates = {
            row.candidate_fingerprint for row in schedule if row.randomization_block == block
        }
        assert candidates == {"baseline", "candidate-a", "candidate-b"}


def test_persisted_schedule_resumes_without_duplicate_completed_entry() -> None:
    with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            candidate = Candidate({"batch_size": 1}, ProposalReason.BASELINE)
            trial_id = database.propose_trial("study", candidate, "candidate")
            entries = build_candidate_schedule(
                candidate_fingerprint="candidate",
                trial_id=trial_id,
                workload_missing_indices={"a": [0], "b": [0]},
                seed=4,
                schedule_reason="optimizer-trial",
            )
            assert database.ensure_phase_schedule("study", "quick", entries) == 2
            assert database.ensure_phase_schedule("study", "quick", entries) == 0
            persisted = database.schedule_entries("study", "quick")
            first_id = int(persisted[0]["schedule_id"])
            database.transition_schedule_entry(first_id, from_status="pending", to_status="running")
            database.transition_schedule_entry(
                first_id, from_status="running", to_status="completed"
            )
            assert database.reconcile_running_schedule_entries("study", "quick") == 0
            pending = database.schedule_entries("study", "quick", pending_only=True)
            assert len(pending) == 1
            assert not validate_schedule(database.schedule_entries("study", "quick"))


def test_failed_schedule_entry_can_be_rearmed_for_a_retry_trial() -> None:
    with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            candidate = Candidate({"batch_size": 1}, ProposalReason.DRIFT_ANCHOR)
            first_trial = database.propose_trial("study", candidate, "candidate")
            first = build_candidate_schedule(
                candidate_fingerprint="candidate",
                trial_id=first_trial,
                workload_missing_indices={"workload": [1]},
                seed=4,
                schedule_reason="drift-check",
            )
            assert database.ensure_phase_schedule("study", "quick", first) == 1
            schedule_id = int(database.schedule_entries("study", "quick")[0]["schedule_id"])
            database.transition_schedule_entry(
                schedule_id, from_status="pending", to_status="running"
            )
            database.transition_schedule_entry(
                schedule_id, from_status="running", to_status="failed"
            )

            retry_trial = database.propose_trial("study", candidate, "candidate")
            retry = build_candidate_schedule(
                candidate_fingerprint="candidate",
                trial_id=retry_trial,
                workload_missing_indices={"workload": [1]},
                seed=5,
                schedule_reason="drift-check",
            )
            assert database.ensure_phase_schedule("study", "quick", retry) == 1
            pending = database.schedule_entries(
                "study", "quick", trial_id=retry_trial, pending_only=True
            )
            assert len(pending) == 1
            assert int(pending[0]["schedule_id"]) == schedule_id
            assert int(pending[0]["seed"]) == 5


def test_incorrect_finalized_sample_merges_trial_telemetry_only_once() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        artifact_dir = root / "trials" / "trial-000001"
        artifact_dir.mkdir(parents=True)
        runner = object.__new__(StudyRunner)
        runner.config = make_config(fixture_path("/tmp/model.gguf"))
        runner.paths = StudyPaths(root)
        runner.study_id = "study"
        runner.phase = PhaseName.QUICK
        runner.tokenizer = "tokenizer"
        runner.dataset_url = "http://127.0.0.1/book.txt"
        runner.benchy = SimpleNamespace(
            run=lambda **_: WorkloadMetrics(
                workload="short",
                prompt_tokens_requested=1024,
                correctness_passed=False,
                correctness_failure_reason="failed correctness",
            )
        )
        candidate = Candidate({}, ProposalReason.BASELINE, fidelity=Fidelity.SMOKE)
        workload = Workload(
            name="short",
            prompt_tokens=1024,
            generation_tokens=16,
            weight=1.0,
            min_fidelity=Fidelity.SMOKE,
            content_profile="plain",
        )
        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            database.ensure_phase("study", PhaseName.QUICK)
            trial_id = database.propose_trial("study", candidate, "candidate")
            with (
                patch("llama_autotune.study.TelemetrySampler", return_value=nullcontext()),
                patch("llama_autotune.study.capture_telemetry", return_value={}),
                patch("llama_autotune.study.summarize_execution_telemetry", return_value={}),
                patch("llama_autotune.study._merge_telemetry_artifact") as merge,
                pytest.raises(CorrectnessError, match="failed correctness"),
            ):
                runner._execute_randomized_samples(
                    database,
                    candidate,
                    trial_id=trial_id,
                    trial=SimpleNamespace(container_id="container", endpoint="http://endpoint"),
                    endpoint=SimpleNamespace(),
                    artifact_dir=artifact_dir,
                    candidate_fingerprint="candidate",
                    benchmark_environment_fingerprint="environment",
                    execution_plan={
                        "short": {
                            "fingerprint": "workload",
                            "missing": [0],
                        }
                    },
                    planned_workloads=[workload],
                    trial_telemetry_path=artifact_dir / "telemetry.jsonl",
                )
            assert merge.call_count == 1
            execution = database.connection.execute(
                "SELECT status FROM workload_executions"
            ).fetchone()
            schedule = database.connection.execute("SELECT status FROM phase_schedules").fetchone()
            assert execution["status"] == "invalid"
            assert schedule["status"] == "failed"


def test_measured_memory_boundary_and_incumbent_child_are_separate() -> None:
    assessment = assess_memory_boundary(
        {
            "gpu": {
                "card0": {"minimum_free_vram_mib": 1024},
                "card1": {"minimum_free_vram_mib": 4096},
            },
            "peak_host_ram_used_gib": 32,
        },
        vram_headroom_threshold_mib=2048,
        maximum_host_ram_gib=64,
    )
    assert assessment.near_memory_boundary
    assert assessment.limiting_device == "card0"
    assert assessment.memory_estimate_confidence == "measured"
    safe = assess_memory_boundary(
        {"gpu": {"card0": {"minimum_free_vram_mib": 8192}}},
        vram_headroom_threshold_mib=2048,
        maximum_host_ram_gib=64,
    )
    assert not safe.near_memory_boundary

    config = make_config(fixture_path("/tmp/model.gguf"))
    settings = replace(
        config.long_context_sentinel,
        run_for_baseline=False,
        run_for_first_candidate_in_branch=False,
        run_every_n_completed_trials=0,
        run_for_new_incumbent=False,
        run_for_incumbent_child=True,
    )
    child = Candidate(
        dict(config.baseline),
        ProposalReason.LOCAL_NEIGHBOR,
        parent_trial_id=1,
    )
    decision = decide_long_context_sentinel(
        settings,
        child,
        completed_trials=2,
        completed_branch_fingerprints=set(),
        sentinel_already_completed=False,
        is_incumbent_child=True,
        is_new_incumbent=False,
    )
    assert decision.reasons == ("incumbent-child",)


def test_execution_telemetry_and_correctness_round_trip_and_exclusion() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        telemetry_path = root / "raw.jsonl"
        before = {
            "memory": {"MemTotal": 8 * 1024**3, "MemAvailable": 6 * 1024**3},
            "rocm": {
                "value": {
                    "card0": {
                        "VRAM Total Memory (B)": 8 * 1024**3,
                        "VRAM Total Used Memory (B)": 2 * 1024**3,
                        "Temperature (Sensor edge) (C)": 60,
                        "sclk clock speed": "1800Mhz",
                    }
                }
            },
        }
        peak = copy.deepcopy(before)
        peak["rocm"]["value"]["card0"]["VRAM Total Used Memory (B)"] = 3 * 1024**3
        peak["rocm"]["value"]["card0"]["Temperature (Sensor edge) (C)"] = 75
        append_jsonl(telemetry_path, peak)
        summary = summarize_execution_telemetry(telemetry_path, before=before, after=before)
        assert summary["peak_vram_by_gpu"]["card0"] == 3072
        assert summary["peak_temperature_by_gpu"]["card0"] == 75
        assert summary["average_clock_by_gpu"]["card0"] == 1800

        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            trial_id = database.propose_trial(
                "study",
                Candidate({"batch_size": 1}, ProposalReason.BASELINE),
                "candidate",
            )
            execution_id = database.start_workload_execution(
                "study",
                trial_id=trial_id,
                phase_id="quick",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                fidelity_requested=1,
                repetition_index=0,
                randomization_block=3,
                prompt_tokens_requested=1024,
                generation_tokens_requested=64,
                raw_artifact_path="sample.json",
            )
            database.finish_workload_execution(
                execution_id,
                WorkloadMetrics(
                    workload="short",
                    prompt_tokens_requested=1024,
                    prompt_tokens_actual=1024,
                    generated_tokens=64,
                    prompt_tps=100,
                    correctness_passed=True,
                ),
                telemetry=summary,
                raw_telemetry_artifact="raw.jsonl",
                contamination_status="external-process",
                contamination_reason="unrelated process",
            )
            row = database.connection.execute(
                "SELECT * FROM workload_executions WHERE execution_id=?",
                (execution_id,),
            ).fetchone()
            assert row["status"] == "invalid"
            assert row["correctness_passed"] == 1
            assert row["peak_ram_mib"] is not None
            assert row["raw_telemetry_artifact"] == "raw.jsonl"
            assert (
                database.compatible_workload_executions(
                    "study",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                )
                == []
            )
            failed_id = database.start_workload_execution(
                "study",
                trial_id=trial_id,
                phase_id="quick",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="failed-workload",
                benchmark_environment_fingerprint="environment",
                fidelity_requested=1,
                repetition_index=0,
                randomization_block=4,
                prompt_tokens_requested=1024,
                generation_tokens_requested=64,
                raw_artifact_path="failed.json",
            )
            database.fail_workload_execution(
                failed_id,
                status="failed",
                reason="request failed",
                telemetry=summary,
                raw_telemetry_artifact="failed.raw.jsonl",
            )
            failed = database.connection.execute(
                "SELECT * FROM workload_executions WHERE execution_id=?",
                (failed_id,),
            ).fetchone()
            assert failed["correctness_passed"] == 0
            assert failed["correctness_failure_reason"] == "request failed"
            assert failed["vram_before_by_gpu_json"] is not None
            assert failed["raw_telemetry_artifact"] == "failed.raw.jsonl"


def test_v7_migration_invalidates_unusable_completed_samples_and_schedule() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "study.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            candidate = Candidate({"batch_size": 1}, ProposalReason.BASELINE)
            trial_id = database.propose_trial("study", candidate, "candidate", phase_id="quick")
            execution_id = database.start_workload_execution(
                "study",
                trial_id=trial_id,
                phase_id="quick",
                candidate_fingerprint="candidate",
                workload_definition_fingerprint="workload",
                benchmark_environment_fingerprint="environment",
                fidelity_requested=0,
                repetition_index=0,
                randomization_block=0,
                prompt_tokens_requested=1024,
                generation_tokens_requested=64,
                raw_artifact_path="invalid.json",
            )
            database.connection.execute(
                """
                UPDATE workload_executions
                SET status='completed', completed_at='now', correctness_passed=0
                WHERE execution_id=?
                """,
                (execution_id,),
            )
            database.connection.execute(
                """
                INSERT INTO phase_schedules(
                    study_id, phase_id, randomization_block, sequence_position,
                    trial_id, candidate_fingerprint, workload_definition_fingerprint,
                    repetition_index, schedule_reason, seed, status, created_at, completed_at
                ) VALUES('study', 'quick', 0, 0, ?, 'candidate', 'workload', 0,
                         'optimizer-trial', 1, 'completed', 'now', 'now')
                """,
                (trial_id,),
            )
            database.connection.execute("UPDATE metadata SET value='6' WHERE key='schema_version'")
            database.connection.commit()

        with StudyDatabase(path) as migrated:
            execution = migrated.connection.execute(
                "SELECT status, excluded_sample_reason FROM workload_executions"
            ).fetchone()
            schedule = migrated.connection.execute("SELECT status FROM phase_schedules").fetchone()
            assert execution["status"] == "invalid"
            assert execution["excluded_sample_reason"]
            assert schedule["status"] == "failed"


@pytest.mark.parametrize(
    (
        "request_succeeded",
        "correctness_passed",
        "qualification_passed",
        "completed_successfully",
    ),
    [
        (False, False, False, 0),
        (True, False, False, 0),
        (True, True, False, 0),
        (True, True, True, 1),
    ],
)
def test_near_full_stress_gate_is_independent(
    request_succeeded: bool,
    correctness_passed: bool,
    qualification_passed: bool,
    completed_successfully: int,
) -> None:
    settings = replace(
        make_config(fixture_path("/tmp/model.gguf")).stress,
        enabled=True,
        minimum_duration_minutes=0,
        minimum_completed_cycles=1,
        restart_cycles=1,
        near_full_cycles=1,
        maximum_request_failures=10,
    )
    result = assess_stress_samples(
        [{"elapsed_seconds": 0, "stable_checkpoint": True}],
        settings,
        completed_cycles=1,
        restart_cycles=1,
        duration_minutes=1,
        request_failures=0,
        unexpected_server_restarts=0,
        memory_reclaimed_after_restart=True,
        near_full_attempted=1,
        near_full_request_succeeded=int(request_succeeded),
        near_full_correctness_passed=int(correctness_passed),
        near_full_qualification_passed=int(qualification_passed),
        near_full_completed_successfully=completed_successfully,
    )
    assert result["near_full_independent_gate_passed"] is bool(completed_successfully)
    assert result["passed"] is bool(completed_successfully)


def test_stress_cycle_persistence_is_idempotent() -> None:
    with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            candidate = Candidate({"batch_size": 1}, ProposalReason.BASELINE)
            trial_id = database.propose_trial("study", candidate, "candidate")
            run_id = database.start_stress_run(
                "study",
                trial_id=trial_id,
                candidate_fingerprint="candidate",
                report_path="stress.json",
            )
            arguments = {
                "restart_index": 0,
                "cycle_index": 0,
                "cycle_type": "near-full",
                "attempted": True,
                "request_succeeded": True,
                "correctness_passed": True,
                "target_prompt_tokens": 260000,
                "actual_prompt_tokens": 260000,
                "generation_tokens": 512,
                "near_full_qualification_passed": True,
                "contamination_status": "clean",
                "failure_reason": None,
                "telemetry_artifact": "cycle.telemetry.json",
                "server_log_artifact": "server.log",
                "evidence": {},
            }
            assert database.add_stress_cycle_result(run_id, **arguments)
            assert not database.add_stress_cycle_result(run_id, **arguments)
            assert len(database.stress_cycle_results(run_id)) == 1


def test_v5_metric_and_cache_migration_preserves_without_reinterpretation() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "study.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            trial_id = database.propose_trial(
                "study",
                Candidate({"batch_size": 1}, ProposalReason.BASELINE),
                "candidate",
            )
            for index, source_names in enumerate(([], ["ttfr"])):
                execution_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint=f"workload-{index}",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=1,
                    repetition_index=0,
                    randomization_block=0,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path=f"{index}.json",
                )
                database.connection.execute(
                    """
                    UPDATE workload_executions
                    SET status='completed', completed_at='2026-01-01T00:00:00Z',
                        ttft_ms=25, ttfr_ms=NULL,
                        source_metric_names_json=?, metric_schema_version=NULL,
                        parser_version=NULL, source_metric_name=NULL,
                        cache_evidence_json=NULL,
                        raw_json=?
                    WHERE execution_id=?
                    """,
                    (
                        canonical_json(source_names),
                        canonical_json(
                            {
                                "source_metric_names": source_names,
                                "cache_evidence": {
                                    "cache_reuse_confirmed": False,
                                },
                            }
                        ),
                        execution_id,
                    ),
                )
            database.connection.execute("UPDATE metadata SET value='5' WHERE key='schema_version'")
            database.connection.commit()
        with StudyDatabase(path) as migrated:
            rows = migrated.connection.execute(
                """
                SELECT ttft_ms, ttfr_ms, parser_version, source_metric_name,
                       cache_evidence_json
                FROM workload_executions ORDER BY execution_id
                """
            ).fetchall()
            assert rows[0]["ttft_ms"] == 25
            assert rows[0]["ttfr_ms"] is None
            assert rows[1]["ttft_ms"] == 25
            assert rows[1]["ttfr_ms"] == 25
            assert rows[1]["parser_version"] == "0.2.1"
            assert '"legacy_evidence":1' in rows[0]["cache_evidence_json"]
        assert list(Path(temporary).glob("study.sqlite3.backup-v5-*"))


@pytest.mark.skipif(
    shutil.which("llama-benchy") is None,
    reason="requires the real llama-benchy 0.4.0 executable on PATH",
)
def test_detected_benchmark_client_capability_model_matches_040_schema() -> None:
    capabilities = BenchyAdapter.inspect("llama-benchy")
    model = benchmark_client_capability_model(capabilities)
    assert model["distribution_version"] == "0.4.0"
    assert model["cache_protocol_support"]
    assert not model["direct_cache_telemetry_support"]
    assert {"ttfr", "est_ppt", "e2e_ttft"} <= set(model["latency_metrics"])
    assert "is_context_prefill_phase" in model["report_schema_fields"]


def test_invalid_atomic_snapshot_without_files_fails_safely() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        destination = Path(temporary)
        with pytest.raises(DiscoveryError, match="recognized files"):
            _prepare_atomic_snapshot(
                destination,
                destination / "final",
                lambda _path: None,
                trust_remote_code=False,
            )


def test_simulator_proves_hardening_without_claiming_hardware_evidence() -> None:
    result = run_simulation(trials=80, seed=42)
    assert result.cache_protocol_policy_passed
    assert not result.cache_strict_direct_without_telemetry_passed
    assert result.apparent_incumbent_before_sentinel
    assert not result.incumbent_after_failed_sentinel
    assert result.measured_memory_boundary_triggered
    assert result.confirmation_schedule_reproducible
    assert result.confirmation_schedule_interleaved
    assert result.stress_non_near_full_gates_passed
    assert not result.stress_near_full_gate_passed
    assert not result.stress_overall_passed
    assert result.simulator_only


def test_sequential_pruning_skips_deferred_long_context_sentinel() -> None:
    from llama_autotune.optimizer.sequential import SequentialPruneDecision

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        artifact_dir = root / "trials" / "trial-000001"
        artifact_dir.mkdir(parents=True)
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = make_config(fixture_path("/tmp/model.gguf"))
        runner.paths = StudyPaths(root)
        runner.study_id = "study"
        runner.phase = PhaseName.QUICK
        runner.tokenizer = "tokenizer"
        runner.dataset_url = "http://127.0.0.1/book.txt"
        calls: list[str] = []

        def fake_run(**kwargs: object) -> WorkloadMetrics:
            workload = kwargs["workload"]
            assert isinstance(workload, Workload)
            calls.append(workload.name)
            return WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                prompt_tokens_actual=workload.prompt_tokens,
                generated_tokens=16,
                prompt_tps=400.0,
                generation_tps=20.0,
                ttfr_ms=100.0,
                correctness_passed=True,
                raw={},
            )

        runner.benchy = SimpleNamespace(run=fake_run)
        runner._sequential_prune_assessment = (  # type: ignore[method-assign]
            lambda *args, **kwargs: SequentialPruneDecision(
                True, mode="test-prune", reason="dominated"
            )
        )
        candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION, fidelity=Fidelity.SMOKE)
        workloads = [
            Workload("short", 1024, 16, 0.5, Fidelity.SMOKE, "english"),
            Workload("small", 4096, 16, 0.5, Fidelity.SMOKE, "english"),
            Workload(
                "long-context-sentinel",
                65536,
                16,
                0.0,
                Fidelity.SMOKE,
                "long-document",
                workload_type="long_context_sentinel",
            ),
        ]
        execution_plan = {
            workload.name: {"fingerprint": f"fp-{workload.name}", "missing": [0]}
            for workload in workloads
        }
        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="config"
            )
            database.ensure_phase("study", PhaseName.QUICK)
            trial_id = database.propose_trial(
                "study", candidate, "candidate", phase_id="quick"
            )
            with (
                patch("llama_autotune.study.TelemetrySampler", return_value=nullcontext()),
                patch("llama_autotune.study.capture_telemetry", return_value={}),
                patch("llama_autotune.study.summarize_execution_telemetry", return_value={}),
                patch("llama_autotune.study._merge_telemetry_artifact"),
            ):
                _summaries, decision = runner._execute_randomized_samples(
                    database,
                    candidate,
                    trial_id=trial_id,
                    trial=SimpleNamespace(container_id="container", endpoint="http://endpoint"),
                    endpoint=SimpleNamespace(),
                    artifact_dir=artifact_dir,
                    candidate_fingerprint="candidate",
                    benchmark_environment_fingerprint="environment",
                    execution_plan=execution_plan,
                    planned_workloads=workloads,
                    trial_telemetry_path=artifact_dir / "telemetry.jsonl",
                )
            assert decision is not None and decision.prune
            assert sorted(calls) == ["short", "small"]
            rows = database.schedule_entries("study", "quick", trial_id=trial_id)
            sentinel = next(
                row
                for row in rows
                if row["workload_definition_fingerprint"] == "fp-long-context-sentinel"
            )
            assert sentinel["status"] == "skipped"


def test_deferred_branch_sentinel_gate_skips_without_pruning_trial() -> None:
    from llama_autotune.optimizer.sequential import DeferredGateDecision

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        artifact_dir = root / "trials" / "trial-000001"
        artifact_dir.mkdir(parents=True)
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = make_config(fixture_path("/tmp/model.gguf"))
        runner.paths = StudyPaths(root)
        runner.study_id = "study"
        runner.phase = PhaseName.QUICK
        runner.tokenizer = "tokenizer"
        runner.dataset_url = "http://127.0.0.1/book.txt"
        calls: list[str] = []

        def fake_run(**kwargs: object) -> WorkloadMetrics:
            workload = kwargs["workload"]
            assert isinstance(workload, Workload)
            calls.append(workload.name)
            return WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                prompt_tokens_actual=workload.prompt_tokens,
                generated_tokens=16,
                prompt_tps=900.0,
                generation_tps=25.0,
                ttfr_ms=130.0,
                correctness_passed=True,
                raw={},
            )

        runner.benchy = SimpleNamespace(run=fake_run)
        runner._sequential_prune_assessment = (  # type: ignore[method-assign]
            lambda *args, **kwargs: None
        )
        runner._deferred_sentinel_admission_assessment = (  # type: ignore[method-assign]
            lambda *args, **kwargs: DeferredGateDecision(
                False, "materially dominated", 0.05
            )
        )
        candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION, fidelity=Fidelity.SMOKE)
        workloads = [
            Workload("short", 1024, 16, 0.5, Fidelity.SMOKE, "english"),
            Workload("small", 4096, 16, 0.5, Fidelity.SMOKE, "english"),
            Workload(
                "long-context-sentinel",
                65536,
                16,
                0.0,
                Fidelity.SMOKE,
                "long-document",
                workload_type="long_context_sentinel",
            ),
        ]
        execution_plan = {
            workload.name: {"fingerprint": f"fp-{workload.name}", "missing": [0]}
            for workload in workloads
        }
        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="config"
            )
            database.ensure_phase("study", PhaseName.QUICK)
            trial_id = database.propose_trial(
                "study", candidate, "candidate", phase_id="quick"
            )
            with (
                patch("llama_autotune.study.TelemetrySampler", return_value=nullcontext()),
                patch("llama_autotune.study.capture_telemetry", return_value={}),
                patch("llama_autotune.study.summarize_execution_telemetry", return_value={}),
                patch("llama_autotune.study._merge_telemetry_artifact"),
            ):
                _summaries, decision = runner._execute_randomized_samples(
                    database,
                    candidate,
                    trial_id=trial_id,
                    trial=SimpleNamespace(container_id="container", endpoint="http://endpoint"),
                    endpoint=SimpleNamespace(),
                    artifact_dir=artifact_dir,
                    candidate_fingerprint="candidate",
                    benchmark_environment_fingerprint="environment",
                    execution_plan=execution_plan,
                    planned_workloads=workloads,
                    trial_telemetry_path=artifact_dir / "telemetry.jsonl",
                    deferred_sentinel_reasons=("first-candidate-in-branch",),
                )
            assert decision is None
            assert sorted(calls) == ["short", "small"]
            assert execution_plan["long-context-sentinel"]["deferred_gate_skipped_samples"] == 1
            rows = database.schedule_entries("study", "quick", trial_id=trial_id)
            sentinel = next(
                row
                for row in rows
                if row["workload_definition_fingerprint"] == "fp-long-context-sentinel"
            )
            assert sentinel["status"] == "skipped"
            assert (artifact_dir / "deferred-sentinel-gate.json").is_file()


def test_sequential_pruning_skips_future_randomization_blocks() -> None:
    from llama_autotune.optimizer.sequential import SequentialPruneDecision

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        artifact_dir = root / "trials" / "trial-000001"
        artifact_dir.mkdir(parents=True)
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = make_config(fixture_path("/tmp/model.gguf"))
        runner.paths = StudyPaths(root)
        runner.study_id = "study"
        runner.phase = PhaseName.QUICK
        runner.tokenizer = "tokenizer"
        runner.dataset_url = "http://127.0.0.1/book.txt"
        calls: list[str] = []

        def fake_run(**kwargs: object) -> WorkloadMetrics:
            workload = kwargs["workload"]
            assert isinstance(workload, Workload)
            calls.append(workload.name)
            return WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                prompt_tokens_actual=workload.prompt_tokens,
                generated_tokens=16,
                prompt_tps=500.0,
                generation_tps=20.0,
                ttfr_ms=100.0,
                correctness_passed=True,
                raw={},
            )

        runner.benchy = SimpleNamespace(run=fake_run)
        runner._sequential_prune_assessment = (  # type: ignore[method-assign]
            lambda *args, **kwargs: SequentialPruneDecision(
                True,
                mode="test-prune",
                reason="dominated",
            )
        )
        candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION, fidelity=Fidelity.CORE)
        workloads = [
            Workload(
                name=name,
                prompt_tokens=1024,
                generation_tokens=16,
                weight=0.5,
                min_fidelity=Fidelity.SMOKE,
                content_profile="english",
            )
            for name in ("a", "b")
        ]
        execution_plan = {
            workload.name: {
                "fingerprint": f"fp-{workload.name}",
                "missing": [0, 1],
            }
            for workload in workloads
        }
        with StudyDatabase(root / "study.sqlite3") as database:
            database.create_study(
                study_id="study",
                name="Study",
                config={},
                config_fingerprint="config",
            )
            database.ensure_phase("study", PhaseName.QUICK)
            trial_id = database.propose_trial("study", candidate, "candidate", phase_id="quick")
            with (
                patch("llama_autotune.study.TelemetrySampler", return_value=nullcontext()),
                patch("llama_autotune.study.capture_telemetry", return_value={}),
                patch("llama_autotune.study.summarize_execution_telemetry", return_value={}),
                patch("llama_autotune.study._merge_telemetry_artifact"),
            ):
                _summaries, decision = runner._execute_randomized_samples(
                    database,
                    candidate,
                    trial_id=trial_id,
                    trial=SimpleNamespace(container_id="container", endpoint="http://endpoint"),
                    endpoint=SimpleNamespace(),
                    artifact_dir=artifact_dir,
                    candidate_fingerprint="candidate",
                    benchmark_environment_fingerprint="environment",
                    execution_plan=execution_plan,
                    planned_workloads=workloads,
                    trial_telemetry_path=artifact_dir / "telemetry.jsonl",
                )
            assert decision is not None and decision.prune
            assert len(calls) == 2
            statuses = [
                str(row["status"])
                for row in database.schedule_entries("study", "quick", trial_id=trial_id)
            ]
            assert statuses.count("completed") == 2
            assert statuses.count("skipped") == 2
            assert sum(plan["executed_new_samples"] for plan in execution_plan.values()) == 2
            skipped = sum(
                plan["sequentially_skipped_samples"] for plan in execution_plan.values()
            )
            assert skipped == 2
            assert (artifact_dir / "sequential-pruning.json").is_file()
