from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from llama_autotune.benchmark.workloads import normalized_cost_consumed
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus, WorkloadMetrics
from llama_autotune.util import json_fingerprint
from tests.helpers import capabilities, make_config


def _optimizer(tmp_path):
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.completed.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    return config, optimizer


def _record(optimizer, candidate, trial_id, score, status=TrialStatus.PROMOTED):
    optimizer.completed.append((candidate, TrialOutcome(status=status, trial_id=trial_id, score=score)))


def test_post38_dynamic_f2_baseline_is_prerequisite_for_new_f2_promotion(tmp_path):
    config, optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]

    f1_baseline = Candidate(dict(config.baseline), ProposalReason.BASELINE, None, Fidelity.CORE)
    layer_f1 = replace(
        base,
        parameters={**base.parameters, "split_mode": "layer", "tensor_split": [0.5, 0.5]},
        fidelity=Fidelity.CORE,
        reason=ProposalReason.PROMOTION,
        parent_trial_id=4,
    )
    row_f1 = replace(
        base,
        parameters={**base.parameters, "split_mode": "row", "tensor_split": None},
        fidelity=Fidelity.CORE,
        reason=ProposalReason.PROMOTION,
        parent_trial_id=5,
    )
    _record(optimizer, f1_baseline, 2, 1.0)
    _record(optimizer, layer_f1, 14, 1.71)
    _record(optimizer, row_f1, 15, 1.12)

    f2_baseline = Candidate(
        dict(f1_baseline.parameters), ProposalReason.BASELINE, 2, Fidelity.EXTENDED
    )
    # This is the dynamic child POST37 enqueued when trial 14 was promoted.
    f2_layer = Candidate(
        dict(layer_f1.parameters), ProposalReason.PROMOTION, 14, Fidelity.EXTENDED
    )
    optimizer.queue.extend([f2_layer, f2_baseline])

    optimizer.prioritize_queue(
        max_fidelity=Fidelity.EXTENDED,
        remaining_normalized_cost=90.0,
        durable_pending_authoritative=True,
    )
    ordered = list(optimizer.queue)
    assert ordered[:2] == [f2_baseline, f2_layer]
    assert optimizer._is_effective_baseline(ordered[0])


def test_post38_superseded_executed_recovery_still_consumes_actual_cost(tmp_path):
    config, optimizer = _optimizer(tmp_path)
    runner = object.__new__(StudyRunner)
    runner.study_id = "study"
    runner.config = config
    runner.optimizer = optimizer
    runner.search_space = optimizer.search_space
    runner.discovery = {}

    candidate = Candidate(
        {**config.baseline, "split_mode": "layer"},
        ProposalReason.PROMOTION,
        parent_trial_id=None,
        fidelity=Fidelity.EXTENDED,
    )
    fp = runner._candidate_fingerprint(candidate)
    db_path = tmp_path / "study.sqlite3"
    with StudyDatabase(db_path) as db:
        db.create_study(study_id="study", name="Study", config={}, config_fingerprint="cfg")
        tid = db.propose_trial(
            "study",
            candidate,
            fp,
            phase_id="standard",
            metadata={
                "candidate_fingerprint": fp,
                "configuration_fingerprint": fp,
                "environment_fingerprint": "env",
            },
        )
        db.start_trial("study", tid)
        workload = next(w for w in config.workloads if w.min_fidelity <= Fidelity.EXTENDED and w.weight > 0)
        definition = {"name": workload.name}
        definition_fp = json_fingerprint(definition)
        db.register_workload_definition("study", name=workload.name, fingerprint=definition_fp, definition=definition)
        execution = db.start_workload_execution(
            "study",
            trial_id=tid,
            phase_id="standard",
            candidate_fingerprint=fp,
            workload_definition_fingerprint=definition_fp,
            benchmark_environment_fingerprint="env",
            fidelity_requested=int(Fidelity.EXTENDED),
            repetition_index=0,
            randomization_block=0,
            prompt_tokens_requested=workload.prompt_tokens,
            generation_tokens_requested=workload.generation_tokens,
            raw_artifact_path="sample.json",
        )
        db.finish_workload_execution(
            execution,
            WorkloadMetrics(
                workload=workload.name,
                prompt_tokens_requested=workload.prompt_tokens,
                generated_tokens=workload.generation_tokens,
                prompt_tps=100.0,
                generation_tps=10.0,
                ttfr_ms=100.0,
                correctness_passed=True,
                raw={},
            ),
        )
        db.finish_trial(
            "study",
            tid,
            TrialOutcome(
                status=TrialStatus.INTERNAL_ERROR,
                trial_id=tid,
                error_class="MissingBaselineEvidence",
                error_message="missing comparable baseline evidence",
            ),
        )

        recovered = runner._recover_missing_baseline_failures(db)
        assert recovered == [candidate]
        row = next(r for r in db.list_trials("study") if int(r["id"]) == tid)
        assert row["status"] == TrialStatus.SUPERSEDED.value
        assert row["resource"]["normalized_cost_actual"] > 0
        assert row["resource"]["failure_cost_accounting"]["raw_measurements_preserved"] is True
        assert normalized_cost_consumed(config, [row]) == row["resource"]["normalized_cost_actual"]
        assert len(db.compatible_workload_executions(
            "study",
            candidate_fingerprint=fp,
            workload_definition_fingerprint=definition_fp,
            benchmark_environment_fingerprint="env",
        )) == 1


def test_post38_recovered_candidate_can_be_requeued_once(tmp_path):
    _config, optimizer = _optimizer(tmp_path)
    base = optimizer._initial_candidates()[1]
    candidate = replace(base, fidelity=Fidelity.EXTENDED, reason=ProposalReason.PROMOTION)
    optimizer.register_persisted(candidate)
    assert optimizer.recover_prerequisite_blocked(candidate) is True
    assert optimizer.recover_prerequisite_blocked(candidate) is False
    assert list(optimizer.queue).count(candidate) == 1


def test_post38_execution_guard_requires_same_fidelity_baseline_workloads(tmp_path, monkeypatch):
    config, optimizer = _optimizer(tmp_path)
    runner = object.__new__(StudyRunner)
    runner.study_id = "study"
    runner.config = config
    runner.optimizer = optimizer
    runner.search_space = optimizer.search_space
    runner.discovery = {}

    candidate = Candidate(
        {**config.baseline, "split_mode": "layer"},
        ProposalReason.PROMOTION,
        parent_trial_id=14,
        fidelity=Fidelity.EXTENDED,
    )
    monkeypatch.setattr(runner, "_baseline_metrics", lambda _db, *, candidate=None, current_metrics=None: None)
    missing = runner._missing_baseline_prerequisite_workloads(SimpleNamespace(), candidate)
    expected = sorted(
        w.name
        for w in config.workloads
        if w.min_fidelity <= Fidelity.EXTENDED and float(w.weight) > 0.0
    )
    assert missing == expected

    baseline = Candidate(
        dict(config.baseline),
        ProposalReason.BASELINE,
        parent_trial_id=2,
        fidelity=Fidelity.EXTENDED,
    )
    assert runner._missing_baseline_prerequisite_workloads(SimpleNamespace(), baseline) == []
