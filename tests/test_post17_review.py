from __future__ import annotations

import copy
import sys
from dataclasses import replace

import pytest

from helpers import capabilities, make_config
from llama_autotune.analysis.scoring import score_confidence, workload_score_confidence
from llama_autotune.errors import EnvironmentChanged
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.optimizer.sequential import evaluate_sequential_prune
from llama_autotune.runtime.docker_runner import build_docker_run_args
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.study import _validate_runtime_gpu_topology
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    RuntimeCapabilities,
    TrialOutcome,
    TrialStatus,
    Workload,
    WorkloadMetrics,
)


def _metric(name: str, values: list[float], *, scalar: float | None = None) -> WorkloadMetrics:
    base = scalar if scalar is not None else values[-1]
    return WorkloadMetrics(
        workload=name,
        prompt_tokens_requested=1024,
        prompt_tps=base * 20,
        generation_tps=base,
        ttfr_ms=1000 / base,
        correctness_passed=True,
        raw={
            "selected_benchmark": {
                "pp_req_throughput": {"values": [item * 20 for item in values]},
                "tg_req_throughput": {"values": values},
                "ttfr": {"values": [1000 / item for item in values]},
            }
        },
    )


def test_stratified_confidence_keeps_variation_from_deeper_workload() -> None:
    workloads = (
        Workload("deep", 1024, 64, 0.5, Fidelity.SMOKE, "english"),
        Workload("shallow", 1024, 64, 0.5, Fidelity.SMOKE, "english"),
    )
    metrics = [_metric("deep", [0.8, 1.0, 1.2, 1.4, 1.6]), _metric("shallow", [1.0])]
    baseline = {
        "deep": _metric("deep", [1.0, 1.0, 1.0, 1.0, 1.0]),
        "shallow": _metric("shallow", [1.0]),
    }
    confidence = score_confidence(metrics, workloads, baseline=baseline, seed=9)
    per_workload = workload_score_confidence(
        metrics, workloads, baseline=baseline, seed=9
    )
    assert confidence.repetitions == 1
    assert confidence.low < confidence.high
    assert per_workload["deep"].repetitions == 5
    assert per_workload["shallow"].repetitions == 1


def test_topology_guard_rejects_missing_or_unverifiable_gpu() -> None:
    initial = {
        "host": {
            "gpu": {
                "backend": "rocm",
                "runtime_order": [
                    {"runtime_index": 0, "unique_id": "0xaaa"},
                    {"runtime_index": 1, "unique_id": "0xbbb"},
                ],
            }
        }
    }
    missing = copy.deepcopy(initial)
    missing["host"]["gpu"]["runtime_order"] = [
        {"runtime_index": 0, "unique_id": "0xaaa"}
    ]
    with pytest.raises(EnvironmentChanged):
        _validate_runtime_gpu_topology(initial, missing)

    unverifiable = copy.deepcopy(initial)
    unverifiable["host"]["gpu"]["runtime_order"] = []
    with pytest.raises(EnvironmentChanged):
        _validate_runtime_gpu_topology(initial, unverifiable)


def test_optimizer_state_records_python_minor_and_rejects_mismatch(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    state = optimizer.state_dict()
    assert state["version"] == 2
    assert state["python_version"] == f"{sys.version_info.major}.{sys.version_info.minor}"
    state["python_version"] = "0.0"
    with pytest.raises(ValueError, match="Python"):
        optimizer.load_state_dict(state)


def test_optimizer_state_v1_remains_migratable(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    state = optimizer.state_dict()
    state["version"] = 1
    state.pop("python_version")
    restored = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    restored.load_state_dict(state)
    assert restored.state_dict()["version"] == 2


def test_diversity_rescue_ignores_weight_zero_and_requires_meaningful_gain(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    incumbent = Candidate(dict(config.baseline), ProposalReason.BASELINE)
    incumbent_outcome = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=1,
        score=1.0,
        resource_summary={"score_components": {"short": 1.0, "sentinel": 1.0}},
    )
    optimizer.completed.append((incumbent, incumbent_outcome))

    config = replace(
        config,
        workloads=(
            Workload("short", 1024, 64, 1.0, Fidelity.SMOKE, "english"),
            Workload("sentinel", 65536, 64, 0.0, Fidelity.SMOKE, "english"),
        ),
    )
    optimizer.config = config
    tiny = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=2,
        score=0.9,
        resource_summary={"score_components": {"short": 1.01, "sentinel": 2.0}},
    )
    assert not optimizer._is_diversity_winner(tiny, Fidelity.SMOKE)
    material = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=3,
        score=0.9,
        resource_summary={"score_components": {"short": 1.06, "sentinel": 1.0}},
    )
    assert optimizer._is_diversity_winner(material, Fidelity.SMOKE)


def test_catastrophic_prune_uses_raw_vectors_when_scalar_is_misleading() -> None:
    workload = Workload("short", 1024, 64, 1.0, Fidelity.SMOKE, "english")
    candidate = _metric("short", [20.0, 20.0], scalar=100.0)
    incumbent = _metric("short", [50.0, 50.0], scalar=50.0)
    decision = evaluate_sequential_prune(
        candidate_metrics=[candidate],
        incumbent_metrics=[incumbent],
        workloads=[workload],
        baseline=None,
        candidate_repetitions={"short": 1},
        incumbent_repetitions={"short": 1},
        minimum_repetitions=2,
        practical_fraction=0.01,
        preserve_diversity=True,
        latency_metric="ttfr_ms",
        seed=42,
    )
    assert decision.prune is True
    assert decision.mode == "catastrophic-one-round"


def test_no_mlock_is_emitted_only_when_runtime_advertises_it(tmp_path) -> None:
    config = make_config(tmp_path / "model.gguf")
    base = capabilities()
    runtime = RuntimeCapabilities(
        version_text=base.version_text,
        help_text=base.help_text,
        device_text=base.device_text,
        flags=frozenset({*base.flags, "--mlock", "--no-mlock"}),
        aliases=base.aliases,
        enum_values=base.enum_values,
    )
    space = build_search_space(config, runtime)
    candidate = Candidate({**config.baseline, "mlock": False}, ProposalReason.BASELINE)
    args = build_docker_run_args(
        config,
        runtime,
        space,
        candidate,
        study_id="study",
        trial_id="1",
        port=18000,
    )
    assert "--no-mlock" in args
