from __future__ import annotations

import json
import tempfile
from pathlib import Path

from llama_autotune.analysis.scoring import score_confidence
from llama_autotune.optimizer.promotion import ConfidenceScore, should_promote
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.phases import PhaseName
from llama_autotune.runtime.docker_runner import _candidate_environment
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import (
    StudyRunner,
    _failure_outcome,
    _validate_runtime_gpu_topology,
)
from llama_autotune.telemetry.sampler import gpu_state
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    RuntimeCapabilities,
    TrialOutcome,
    TrialStatus,
    WorkloadMetrics,
)
from tests.helpers import capabilities, make_config, fixture_path


def test_oom_classifier_rejects_incidental_substrings() -> None:
    for text in ("no room left", "zoom factor invalid", "bloom filter failed", "room-id-123"):
        assert _failure_outcome(RuntimeError(text), "").status is not TrialStatus.OOM
    assert _failure_outcome(RuntimeError("OOM"), "").status is TrialStatus.OOM
    assert _failure_outcome(RuntimeError("HIP error: out of memory"), "").status is TrialStatus.OOM
    assert _failure_outcome(RuntimeError("CUDA_ERROR_OUT_OF_MEMORY"), "").status is TrialStatus.OOM


def test_first_oom_retries_once_before_learning_memory_boundary() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    runtime = capabilities()
    space = build_search_space(config, runtime)
    validator = CandidateValidator(config, runtime, space)
    optimizer = RacingOptimizer(config, space, validator)
    # post24 makes the canonical smoke baseline an unconditional calibration
    # prerequisite.  Exercise the OOM retry invariant after that calibration
    # work has been dequeued, matching the order reachable through the public
    # proposer.
    calibration = optimizer.propose(max_fidelity=Fidelity.SMOKE)
    assert calibration is not None
    assert calibration.reason is ProposalReason.BASELINE
    failed = Candidate(
        {**config.baseline, "batch_size": 4096, "ubatch_size": 512, "spec_type": "draft-mtp"},
        ProposalReason.RANDOM_EXPLORATION,
    )
    first = TrialOutcome(status=TrialStatus.OOM, trial_id=9)
    optimizer.observe(failed, first)
    assert optimizer.empirical_memory_model["oom_failures"] == []
    retry = optimizer.propose(max_fidelity=Fidelity.SMOKE)
    assert retry is not None
    assert retry.reason is ProposalReason.OOM_RETRY
    second = TrialOutcome(status=TrialStatus.OOM, trial_id=10)
    optimizer.observe(retry, second)
    assert second.resource_summary["oom_confirmed"] is True
    assert len(optimizer.empirical_memory_model["oom_failures"]) == 1
    dominated = Candidate(
        {**config.baseline, "batch_size": 8192, "ubatch_size": 1024, "spec_type": "draft-mtp"},
        ProposalReason.RANDOM_EXPLORATION,
    )
    assert not validator.memory_precheck(dominated, optimizer.empirical_memory_model).valid


def test_memory_boundary_does_not_cross_gpu_layer_branch() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    runtime = capabilities()
    space = build_search_space(config, runtime)
    validator = CandidateValidator(config, runtime, space)
    optimizer = RacingOptimizer(config, space, validator)
    failed = Candidate(
        {**config.baseline, "batch_size": 4096, "ubatch_size": 512, "gpu_layers": 999},
        ProposalReason.OOM_RETRY,
    )
    optimizer.observe(failed, TrialOutcome(status=TrialStatus.OOM, trial_id=11))
    lower_offload = Candidate(
        {**config.baseline, "batch_size": 8192, "ubatch_size": 1024, "gpu_layers": 64},
        ProposalReason.RANDOM_EXPLORATION,
    )
    assert validator.memory_precheck(lower_offload, optimizer.empirical_memory_model).valid


def test_temperature_sensor_selection_is_order_independent_and_hottest() -> None:
    a = {
        "rocm": {
            "value": {
                "card0": {
                    "Temperature (Sensor junction) (C)": "86.0",
                    "Temperature (Sensor edge) (C)": "64.0",
                    "Temperature (Sensor memory) (C)": "78.0",
                }
            }
        }
    }
    b = {
        "rocm": {
            "value": {
                "card0": {
                    "Temperature (Sensor memory) (C)": "78.0",
                    "Temperature (Sensor edge) (C)": "64.0",
                    "Temperature (Sensor junction) (C)": "86.0",
                }
            }
        }
    }
    for snapshot in (a, b):
        state = gpu_state(snapshot)["card0"]
        # The generic field has an unambiguous backward-compatible meaning: the
        # hottest observed sensor.  Sensor-specific safety uses the explicit fields.
        assert state["temperature_c"] == 86.0
        assert state["temperature_max_c"] == 86.0
        assert state["temperature_edge_c"] == 64.0
        assert state["temperature_junction_c"] == 86.0
        assert state["temperature_memory_c"] == 78.0


def test_cache_type_search_intersects_advertised_enum() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    base = capabilities()
    runtime = RuntimeCapabilities(
        version_text=base.version_text,
        help_text=base.help_text,
        device_text=base.device_text,
        flags=base.flags,
        aliases=base.aliases,
        enum_values={
            **base.enum_values,
            "--cache-type-k": ("f16", "q8_0"),
            "--cache-type-v": ("f16",),
        },
    )
    space = build_search_space(config, runtime)
    assert space.get("cache_type_k").values == ("f16", "q8_0")
    assert space.get("cache_type_v").values == ("f16",)


def test_promotion_requires_practical_margin_unless_diversity_winner() -> None:
    incumbent = ConfidenceScore(1.0, 1.0, 1.0, 2)
    marginal = ConfidenceScore(1.0, 0.99, 1.005, 1)
    clear = ConfidenceScore(1.02, 1.02, 1.02, 1)
    assert not should_promote(marginal, incumbent, practical_fraction=0.01)
    assert should_promote(clear, incumbent, practical_fraction=0.01)
    assert should_promote(
        marginal, incumbent, practical_fraction=0.01, diversity_winner=True
    )


def test_score_confidence_uses_honest_common_repetition_count() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    metric = WorkloadMetrics(
        workload="short",
        prompt_tokens_requested=1024,
        prompt_tps=100.0,
        generation_tps=50.0,
        ttfr_ms=10.0,
        correctness_passed=True,
        raw={
            "selected_benchmark": {
                "pp_req_throughput": {"values": [95, 100, 105]},
                "tg_req_throughput": {"values": [48, 49, 50, 51, 52]},
                "ttfr": {"values": [10, 10, 10, 10]},
            }
        },
    )
    confidence = score_confidence(
        [metric], config.workloads, baseline={metric.workload: metric}, seed=7
    )
    assert confidence.repetitions == 3


def test_gpu_mapping_falls_back_to_runtime_card_when_uuid_mapping_is_missing() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.current_environment = {
        "host": {
            "gpu": {
                "runtime_order": [
                    {"runtime_index": 0, "runtime_key": None, "matched": False},
                    {"runtime_index": 1, "runtime_key": "card3", "matched": True},
                ]
            }
        }
    }
    candidate = Candidate(dict(config.baseline), ProposalReason.BASELINE)
    assert runner._selected_gpu_cards(candidate) == {"card0", "card3"}


def test_nvidia_container_environment_requests_pci_bus_order() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    values = _candidate_environment(config, dict(config.baseline))
    assert values["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_drift_reference_stays_fixed_and_history_is_bounded() -> None:
    config = make_config(fixture_path("/tmp/model.gguf"))
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    baseline = Candidate(dict(config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.SMOKE)
    optimizer.observe(
        baseline,
        TrialOutcome(status=TrialStatus.COMPLETED, trial_id=1, score=1.0),
    )
    for trial_id in range(2, 72):
        anchor = Candidate(
            dict(config.baseline), ProposalReason.DRIFT_ANCHOR, fidelity=Fidelity.SMOKE
        )
        outcome = TrialOutcome(status=TrialStatus.COMPLETED, trial_id=trial_id, score=1.2)
        optimizer.observe(anchor, outcome)
        assert outcome.resource_summary["anchor_drift"]["reference_score"] == 1.0
    assert len(optimizer.anchor_scores) == 64
    assert optimizer.anchor_scores[0] == 1.0


def test_events_jsonl_is_rebuilt_from_committed_sqlite_rows_only() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "study.sqlite3"
        with StudyDatabase(path) as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="abc"
            )
            try:
                with database.connection:
                    database._event("study", None, "phantom", {"bad": True})
                    raise RuntimeError("force rollback")
            except RuntimeError:
                pass
        event_lines = (Path(temporary) / "events.jsonl").read_text().splitlines()
        lines = [json.loads(line) for line in event_lines]
        assert all(item["event"] != "phantom" for item in lines)


def test_nonrepeatable_proposal_is_idempotent_across_crash_window() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="abc"
            )
            candidate = Candidate({"batch_size": 4096}, ProposalReason.RANDOM_EXPLORATION)
            metadata = {
                "candidate_fingerprint": "candidate",
                "environment_fingerprint": "environment",
            }
            first = database.propose_trial("study", candidate, "params", metadata=metadata)
            second = database.propose_trial("study", candidate, "params", metadata=metadata)
            assert second == first
            retry = Candidate({"batch_size": 4096}, ProposalReason.OOM_RETRY)
            retry_a = database.propose_trial("study", retry, "params", metadata=metadata)
            retry_b = database.propose_trial("study", retry, "params", metadata=metadata)
            assert retry_a != retry_b


def test_contamination_invalidation_can_target_one_atomic_execution() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="abc"
            )
            database.ensure_phase("study", PhaseName.QUICK)
            candidate = Candidate({"batch_size": 4096}, ProposalReason.RANDOM_EXPLORATION)
            trial_id = database.propose_trial("study", candidate, "params", phase_id="quick")
            database.start_trial("study", trial_id)
            ids = []
            for rep in (0, 1):
                execution_id = database.start_workload_execution(
                    "study",
                    trial_id=trial_id,
                    phase_id="quick",
                    candidate_fingerprint="candidate",
                    workload_definition_fingerprint="workload",
                    benchmark_environment_fingerprint="environment",
                    fidelity_requested=0,
                    repetition_index=rep,
                    randomization_block=rep,
                    prompt_tokens_requested=1024,
                    generation_tokens_requested=64,
                    raw_artifact_path=f"raw-{rep}.json",
                )
                database.finish_workload_execution(
                    execution_id,
                    WorkloadMetrics(
                        workload="short",
                        prompt_tokens_requested=1024,
                        generation_tps=50.0,
                        correctness_passed=True,
                    ),
                    raw_telemetry_artifact=f"telemetry-{rep}.jsonl",
                )
                ids.append(execution_id)
            assert database.invalidate_workload_execution_for_contamination(
                "study", ids[0], reason="external process"
            )
            rows = database.trial_workload_executions("study", trial_id)
            assert rows[0]["status"] == "invalid"
            assert rows[1]["status"] == "completed"


def test_runtime_gpu_topology_guard_rejects_physical_index_swap() -> None:
    initial = {
        "host": {
            "gpu": {
                "backend": "rocm",
                "runtime_order": [
                    {"runtime_index": 0, "unique_id": "0xaaa", "runtime_key": "card2"},
                    {"runtime_index": 1, "unique_id": "0xbbb", "runtime_key": "card3"},
                ],
            }
        }
    }
    same = {
        "host": {
            "gpu": {
                "backend": "rocm",
                "runtime_order": [
                    {"runtime_index": 0, "uuid": "GPU-aaa", "runtime_key": "card2"},
                    {"runtime_index": 1, "uuid": "GPU-bbb", "runtime_key": "card3"},
                ],
            }
        }
    }
    assert _validate_runtime_gpu_topology(initial, same)["compatible"] is True
    swapped = {
        "host": {
            "gpu": {
                "backend": "rocm",
                "runtime_order": [
                    {"runtime_index": 0, "unique_id": "0xbbb", "runtime_key": "card3"},
                    {"runtime_index": 1, "unique_id": "0xaaa", "runtime_key": "card2"},
                ],
            }
        }
    }
    from llama_autotune.errors import EnvironmentChanged

    try:
        _validate_runtime_gpu_topology(initial, swapped)
    except EnvironmentChanged:
        pass
    else:
        raise AssertionError("physical GPU index swap must invalidate evidence reuse")


def test_unconfirmed_oom_does_not_consume_candidate_trial_cap() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
            database.create_study(
                study_id="study", name="Study", config={}, config_fingerprint="abc"
            )
            database.ensure_phase("study", PhaseName.SMOKE)
            original = Candidate({"batch_size": 4096}, ProposalReason.BASELINE)
            first = database.propose_trial("study", original, "same", phase_id="smoke")
            database.finish_trial(
                "study", first, TrialOutcome(TrialStatus.OOM, trial_id=first)
            )
            assert database.phase_trial_count("study", "smoke") == 0
            retry = Candidate({"batch_size": 4096}, ProposalReason.OOM_RETRY)
            second = database.propose_trial("study", retry, "same", phase_id="smoke")
            database.finish_trial(
                "study", second, TrialOutcome(TrialStatus.OOM, trial_id=second)
            )
            assert database.phase_trial_count("study", "smoke") == 1
