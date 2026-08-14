from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import Path

from helpers import config_mapping
from llama_autotune.benchmark.protocol_cost import BenchmarkProtocolContract
from llama_autotune.benchmark.workloads import workload_cost_breakdown
from llama_autotune.config.schema import StudyConfig
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.study import StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason, Workload


def _config(tmp_path: Path) -> StudyConfig:
    data = config_mapping(tmp_path / "model.gguf")
    data["study"]["normalized_cost_budget"] = 1000.0
    data["gpu_topology"] = {
        "policy": "fixed",
        "devices": [0, 1],
        "allow_reordering": False,
        "split_modes": ["tensor", "layer", "row"],
        "tune_tensor_split": True,
        "minimum_tensor_split_share": 0.25,
        "tune_main_gpu": True,
        "tune_mtp_draft_device": True,
    }
    data["benchmark"]["runs_by_fidelity"] = [1, 2, 3, 3, 3, 7]
    return StudyConfig.from_mapping(data)


def _optimizer(config: StudyConfig) -> RacingOptimizer:
    from helpers import capabilities

    caps = capabilities()
    enum_values = dict(caps.enum_values)
    enum_values["--split-mode"] = ("none", "layer", "row", "tensor")
    caps = replace(caps, enum_values=enum_values)
    space = build_search_space(
        config,
        caps,
        {
            "cpu": {"logical_count": 24, "thread_siblings": {}},
            "gpu": {"devices": [{}, {}, {}, {}]},
        },
    )
    return RacingOptimizer(config, space, CandidateValidator(config, caps, space))


def test_near_full_finalist_is_released_before_adaptive_breadth(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    baseline = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)

    adaptive = Candidate(
        {**baseline.parameters, "batch_size": 2048},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    finalist = Candidate(
        dict(baseline.parameters),
        ProposalReason.PROMOTION,
        parent_trial_id=20,
        fidelity=Fidelity.NEAR_FULL,
    )
    optimizer.queue = deque([adaptive])
    optimizer.finalist_pool = [finalist]
    optimizer.seen.clear()

    result = optimizer.prioritize_queue(max_fidelity=Fidelity.NEAR_FULL)

    assert result["released_finalists"] == 1
    assert optimizer.finalist_pool == []
    assert optimizer.queue[0].fidelity == Fidelity.NEAR_FULL
    assert optimizer.queue[0].parent_trial_id == 20
    assert any(item.reason == ProposalReason.ADAPTIVE_REFINEMENT for item in optimizer.queue)


def test_near_full_finalist_stays_held_when_phase_cannot_run_it(tmp_path: Path) -> None:
    config = _config(tmp_path)
    optimizer = _optimizer(config)
    baseline = next(c for c in optimizer.queue if c.reason == ProposalReason.BASELINE)
    finalist = Candidate(
        dict(baseline.parameters),
        ProposalReason.PROMOTION,
        parent_trial_id=20,
        fidelity=Fidelity.NEAR_FULL,
    )
    optimizer.queue = deque()
    optimizer.finalist_pool = [finalist]
    optimizer.seen.clear()

    result = optimizer.prioritize_queue(max_fidelity=Fidelity.FINALIST)

    assert result["released_finalists"] == 0
    assert optimizer.queue == deque()
    assert optimizer.finalist_pool == [finalist]


def _cache_workload(*, required: bool = False) -> Workload:
    return Workload(
        name="cached-short-followup",
        prompt_tokens=256,
        generation_tokens=512,
        weight=0.0,
        min_fidelity=Fidelity.EXTENDED,
        content_profile="english",
        prefix_cached=True,
        workload_type="cached_followup",
        cached_prefix_tokens=32768,
        new_prompt_tokens=256,
        cache_reuse_expected=True,
        required=required,
    )


def _fallback_row(index: int) -> dict:
    return {
        "repetition_index": index,
        "derived_evidence_classification": {
            "evidence": {
                "cache_reuse_status": "fallback",
                "fallback_full_reprocessing_detected": True,
                "cache_semantic_valid": False,
            }
        },
    }


def test_optional_cache_repeats_suppress_only_after_two_explicit_fallbacks(tmp_path: Path) -> None:
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = _config(tmp_path)
    workload = _cache_workload(required=False)

    one = runner._cache_repeat_suppression_state(
        workload, [_fallback_row(0)], target_repetitions=3
    )
    two = runner._cache_repeat_suppression_state(
        workload, [_fallback_row(0), _fallback_row(1)], target_repetitions=3
    )

    assert one["suppress"] is False
    assert one["suppressed_indices"] == []
    assert two["suppress"] is True
    assert two["explicit_fallback_indices"] == [0, 1]
    assert two["suppressed_indices"] == [2]


def test_required_cache_workload_never_suppresses(tmp_path: Path) -> None:
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = _config(tmp_path)
    state = runner._cache_repeat_suppression_state(
        _cache_workload(required=True),
        [_fallback_row(0), _fallback_row(1)],
        target_repetitions=3,
    )
    assert state["enabled"] is False
    assert state["suppress"] is False


def test_suppressed_repetition_has_truthful_separate_physical_ledger(tmp_path: Path) -> None:
    config = _config(tmp_path)
    workload = _cache_workload(required=False)
    # Minimal exact contract; the API under test is accounting separation rather
    # than protocol discovery.
    contract = BenchmarkProtocolContract(
        protocol="post45-test",
        main_warmup_runs=0,
        workload_prompt_tokens=None,
        cache_prefill_probe_tokens=32768,
        token_legs=(),
    )
    baseline = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        occupied_unusable_repetitions=2,
        cache_status="fallback",
    )
    suppressed = workload_cost_breakdown(
        config,
        Fidelity.EXTENDED,
        workload,
        protocol_contract=contract,
        occupied_unusable_repetitions=2,
        suppressed_repetitions=1,
        cache_status="fallback",
    )

    assert baseline.executions_to_run == 1
    assert suppressed.executions_to_run == 0
    assert suppressed.suppressed_repetitions == 1
    assert suppressed.physical_tokens_reserved < baseline.physical_tokens_reserved
    assert suppressed.suppression_avoided_physical_tokens > 0
    assert suppressed.reuse_avoided_physical_tokens == 0


def test_live_cache_fallback_suppresses_third_repetition(tmp_path: Path, monkeypatch) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from llama_autotune.storage.database import StudyDatabase
    from llama_autotune.study import StudyPaths
    from llama_autotune.types import WorkloadMetrics

    config = _config(tmp_path)
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.paths = StudyPaths(tmp_path / "study")
    runner.paths.root.mkdir(parents=True)
    runner.study_id = "study"
    from llama_autotune.phases import PhaseName
    runner.phase = PhaseName.DEEP
    runner.tokenizer = "tokenizer"
    runner.dataset_url = "http://127.0.0.1/book.txt"
    runner._sequential_prune_assessment = lambda *args, **kwargs: None  # type: ignore[method-assign]

    class FakeDocker:
        def __init__(self) -> None:
            self.text = "boot\n"

        def logs(self, _container_id: str) -> str:
            return self.text

    docker = FakeDocker()
    runner.docker = docker
    calls: list[int] = []

    def fake_run(**_kwargs):
        calls.append(len(calls))
        docker.text += (
            f"task {len(calls)} forcing full prompt re-processing due to lack of cache data\n"
        )
        return WorkloadMetrics(
            workload="cached-short-followup",
            prompt_tokens_requested=256,
            prompt_tokens_actual=33024,
            generated_tokens=512,
            prompt_tps=500.0,
            generation_tps=50.0,
            ttfr_ms=100.0,
            correctness_passed=True,
            raw={
                "cache_evidence": {
                    "prefix_cache_protocol_requested": True,
                    "prefix_cache_protocol_completed": True,
                    "cached_prefix_tokens_requested": 32768,
                    "new_prompt_tokens_requested": 256,
                }
            },
        )

    runner.benchy = SimpleNamespace(run=fake_run)

    class FakeTrial:
        container_id = "container"
        endpoint = "http://endpoint"

        def capture_logs(self) -> str:
            from llama_autotune.util import atomic_write_text
            artifact = tmp_path / "study" / "trials" / "trial-000001" / "server.log"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(artifact, docker.text)
            return docker.text

    workload = _cache_workload(required=False)
    candidate = Candidate({}, ProposalReason.RANDOM_EXPLORATION, fidelity=Fidelity.EXTENDED)
    artifact_dir = runner.paths.root / "trials" / "trial-000001"
    artifact_dir.mkdir(parents=True)
    execution_plan = {
        workload.name: {
            "fingerprint": "cache-fp",
            "missing": [0, 1, 2],
            "target_repetitions": 3,
            "cache_fallback_suppressed_samples": 0,
        }
    }

    monkeypatch.setattr("llama_autotune.study.TelemetrySampler", lambda *a, **k: nullcontext())
    monkeypatch.setattr("llama_autotune.study.capture_telemetry", lambda *a, **k: {})
    monkeypatch.setattr("llama_autotune.study.summarize_execution_telemetry", lambda *a, **k: {})
    monkeypatch.setattr("llama_autotune.study._merge_telemetry_artifact", lambda *a, **k: None)

    with StudyDatabase(runner.paths.database) as database:
        database.create_study(
            study_id="study", name="Study", config={}, config_fingerprint="config"
        )
        database.ensure_phase("study", runner.phase)
        database.register_workload_definition(
            "study",
            name=workload.name,
            fingerprint="cache-fp",
            definition={
                "name": workload.name,
                "cache_reuse_expected": True,
            },
        )
        trial_id = database.propose_trial(
            "study", candidate, "candidate", phase_id=runner.phase.value
        )
        runner._execute_randomized_samples(
            database,
            candidate,
            trial_id=trial_id,
            trial=FakeTrial(),
            endpoint=SimpleNamespace(),
            artifact_dir=artifact_dir,
            candidate_fingerprint="candidate",
            benchmark_environment_fingerprint="environment",
            execution_plan=execution_plan,
            planned_workloads=[workload],
            trial_telemetry_path=artifact_dir / "telemetry.jsonl",
        )
        schedules = database.schedule_entries("study", runner.phase.value, trial_id=trial_id)
        classifications = database.latest_workload_evidence_classifications("study")

    assert len(calls) == 2
    assert [row["status"] for row in schedules].count("completed") == 2
    assert [row["status"] for row in schedules].count("skipped") == 1
    assert execution_plan[workload.name]["cache_fallback_suppressed_samples"] == 1
    assert len(classifications) == 2
    assert {row["classification"] for row in classifications.values()} == {"fallback"}
