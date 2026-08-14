from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_autotune.config.schema import PhaseBudgetSettings
from llama_autotune.optimizer.racing import (
    CONVERGENCE_EVIDENCE_PROTOCOL,
    RacingOptimizer,
)
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyRunner
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
)
from tests.helpers import capabilities, make_config


def _optimizer(tmp_path) -> RacingOptimizer:
    config = make_config(tmp_path / "model.gguf")
    runtime = capabilities()
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    optimizer.completed.clear()
    optimizer.observed_trial_ids.clear()
    return optimizer


def _fresh_resource(**extra):
    return {
        "convergence_evidence": {
            "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
            "fresh_objective_executions": 3,
            "eligible": True,
            "source": "post42-test",
        },
        **extra,
    }


def test_recovered_promotion_uses_same_pending_sentinel_gate_as_live_observation(
    tmp_path,
) -> None:
    optimizer = _optimizer(tmp_path)
    parent = Candidate(
        dict(optimizer.config.baseline),
        ProposalReason.PROMOTION,
        parent_trial_id=2,
        fidelity=Fidelity.EXTENDED,
    )
    pending = TrialOutcome(
        TrialStatus.PROMOTED,
        trial_id=17,
        score=1.0,
        qualified=False,
        resource_summary=_fresh_resource(
            long_context_sentinel={"incumbent_pending_sentinel": True}
        ),
    )
    optimizer.completed.append((parent, pending))

    assert not optimizer.promotion_eligibility(parent, pending).eligible
    assert optimizer.recover_corrected_promotions(max_fidelity=Fidelity.FINALIST) == []
    assert not optimizer.queue

    pending.resource_summary["long_context_sentinel"][
        "incumbent_pending_sentinel"
    ] = False
    recovered = optimizer.recover_corrected_promotions(
        max_fidelity=Fidelity.FINALIST
    )
    assert [item["source_trial_id"] for item in recovered] == [17]
    assert list(optimizer.queue)[0].fidelity is Fidelity.FINALIST


def test_recovery_fails_closed_for_comparability_freshness_and_required_qualification(
    tmp_path,
) -> None:
    optimizer = _optimizer(tmp_path)
    candidate = Candidate(
        dict(optimizer.config.baseline),
        ProposalReason.PROMOTION,
        fidelity=Fidelity.CORE,
    )
    cases = (
        {
            "comparison_evidence": {
                "protocol": "wrong-protocol",
                "comparable": True,
            }
        },
        {
            "convergence_evidence": {
                "protocol": CONVERGENCE_EVIDENCE_PROTOCOL,
                "fresh_objective_executions": 0,
                "eligible": False,
            }
        },
        _fresh_resource(
            promotion_policy={"qualification_required": True}
        ),
    )
    failed_checks = []
    for resource in cases:
        outcome = TrialOutcome(
            TrialStatus.PROMOTED,
            trial_id=10 + len(failed_checks),
            score=1.1,
            qualified=False,
            resource_summary=resource,
        )
        decision = optimizer.promotion_eligibility(candidate, outcome)
        assert not decision.eligible
        failed_checks.extend(decision.reasons)
    assert "comparable_evidence" in failed_checks
    assert "fresh_objective_evidence" in failed_checks
    assert "qualification_satisfied" in failed_checks


class _BudgetDatabase:
    def __init__(self) -> None:
        self.trials: list[dict] = []
        self.extensions: dict[tuple[str, str | None], float] = {}

    def list_trials(self, _study_id, **_kwargs):
        return list(self.trials)

    def recovery_budget_allowance_total(self, _study_id, _phase_id):
        return 0.0

    def recovery_budget_allowances(self, _study_id, _phase_id):
        return []

    def budget_extension_total(self, _study_id, *, scope, phase_id=None):
        return self.extensions.get((scope, phase_id if scope == "phase" else None), 0.0)

    def budget_extensions(self, _study_id):
        return [
            {
                "scope": scope,
                "phase_id": phase_id,
                "amount": amount,
            }
            for (scope, phase_id), amount in self.extensions.items()
        ]


def _deep_runner(
    tmp_path,
    *,
    phase_budget: float,
) -> tuple[StudyRunner, _BudgetDatabase, Candidate, Candidate]:
    optimizer = _optimizer(tmp_path)
    config = replace(
        optimizer.config,
        study=replace(
            optimizer.config.study,
            normalized_cost_budget=500.0,
            max_trials=0,
        ),
        phases={
            PhaseName.DEEP.value: PhaseBudgetSettings(
                normalized_cost_budget=phase_budget
            )
        },
        long_context_sentinel=replace(
            optimizer.config.long_context_sentinel,
            enabled=False,
        ),
    )
    optimizer.config = config
    optimizer.validator = SimpleNamespace(
        validate=lambda _candidate: SimpleNamespace(valid=True)
    )
    baseline = Candidate(
        dict(config.baseline),
        ProposalReason.BASELINE,
        parent_trial_id=17,
        fidelity=Fidelity.FINALIST,
    )
    layer = Candidate(
        {**config.baseline, "split_mode": "layer", "tensor_split": [0.5, 0.5]},
        ProposalReason.PROMOTION,
        parent_trial_id=16,
        fidelity=Fidelity.FINALIST,
    )
    cheap = Candidate(
        {**config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        parent_trial_id=16,
        fidelity=Fidelity.SMOKE,
    )
    optimizer.queue.extend([baseline, *[cheap for _ in range(30)], layer])

    runner = object.__new__(StudyRunner)
    runner.study_id = "post41-shape"
    runner.config = config
    runner.optimizer = optimizer
    runner.validator = optimizer.validator
    runner.search_space = optimizer.search_space
    runner.discovery = {}
    runner.current_environment = None
    runner.phase = PhaseName.DEEP
    runner.phase_policy = PHASE_POLICIES[PhaseName.DEEP]
    runner.paths = SimpleNamespace(database=Path(__file__))
    runner._sentinel_decision = lambda *_a, **_k: SimpleNamespace(  # type: ignore[method-assign]
        run=False, reasons=()
    )
    runner._incremental_candidate_cost = lambda _db, candidate, **_k: (  # type: ignore[method-assign]
        (160.5 if candidate.fidelity is Fidelity.FINALIST else 1.0),
        0.0,
        (160.5 if candidate.fidelity is Fidelity.FINALIST else 1.0),
    )
    return runner, _BudgetDatabase(), baseline, layer


def test_post41_shaped_deep_240_rejects_orphan_f3_baseline(tmp_path) -> None:
    runner, database, baseline, _layer = _deep_runner(tmp_path, phase_budget=240.0)

    decision = runner._budget_admission_decision(database, baseline)

    assert not decision.allowed
    assert "minimum useful high-fidelity comparison is infeasible" in str(
        decision.reason
    )
    assert "comparison required=321" in str(decision.reason)
    assert runner._active_comparison_reservations(database) == []
    feasibility = runner._phase_comparison_feasibility(database)
    assert feasibility["scientific_purpose_feasible"] is False
    assert feasibility["minimum_comparison"]["required_cost"] == pytest.approx(321.0)


def test_durable_extensions_make_phase_and_study_comparison_feasible_independently(
    tmp_path,
) -> None:
    runner, database, baseline, _layer = _deep_runner(tmp_path, phase_budget=240.0)
    runner.config = replace(
        runner.config,
        study=replace(runner.config.study, normalized_cost_budget=240.0),
    )
    runner.optimizer.config = runner.config
    database.extensions[("phase", PhaseName.DEEP.value)] = 81.0

    phase_only = runner._budget_admission_decision(database, baseline)

    assert not phase_only.allowed
    assert phase_only.phase_budget_extension == pytest.approx(81.0)
    assert phase_only.phase_effective_budget == pytest.approx(321.0)
    assert phase_only.study_effective_budget == pytest.approx(240.0)
    assert "study available after existing reserves=240" in str(phase_only.reason)

    database.extensions[("study", None)] = 81.0
    extended = runner._budget_admission_decision(database, baseline)
    feasibility = runner._phase_comparison_feasibility(database)

    assert extended.allowed
    assert extended.study_budget_extension == pytest.approx(81.0)
    assert extended.study_effective_budget == pytest.approx(321.0)
    assert feasibility["phase_budget_extension"] == pytest.approx(81.0)
    assert feasibility["study_budget_extension"] == pytest.approx(81.0)
    assert feasibility["effective_phase_budget"] == pytest.approx(321.0)
    assert feasibility["effective_study_budget"] == pytest.approx(321.0)
    assert feasibility["scientific_purpose_feasible"] is True


def test_comparison_reserve_blocks_f0_tail_but_funds_challenger(tmp_path) -> None:
    runner, database, baseline, layer = _deep_runner(tmp_path, phase_budget=321.0)
    cheap = next(
        candidate
        for candidate in runner.optimizer.queue
        if candidate.fidelity is Fidelity.SMOKE
    )
    baseline_decision = runner._budget_admission_decision(database, baseline)
    assert baseline_decision.allowed
    runner._bind_comparison_member(
        database, baseline, trial_id=18, required_cost=baseline_decision.required_cost
    )
    database.trials.append(
        {
            "status": TrialStatus.RUNNING.value,
            "fidelity": int(Fidelity.FINALIST),
            "phase_id": PhaseName.DEEP.value,
            "resource": {"normalized_cost_reserved": 160.5},
        }
    )

    cheap_decision = runner._budget_admission_decision(database, cheap)
    layer_decision = runner._budget_admission_decision(database, layer)

    assert not cheap_decision.allowed
    assert cheap_decision.comparison_reserved_cost == pytest.approx(160.5)
    assert layer_decision.allowed
    assert layer_decision.comparison_role == "balanced_challenger"


def test_invalid_member_releases_reserve_without_a_scheduler_loop(tmp_path) -> None:
    runner, database, baseline, _layer = _deep_runner(tmp_path, phase_budget=321.0)
    cheap = next(
        candidate
        for candidate in runner.optimizer.queue
        if candidate.fidelity is Fidelity.SMOKE
    )
    admission = runner._budget_admission_decision(database, baseline)
    runner._bind_comparison_member(
        database, baseline, trial_id=18, required_cost=admission.required_cost
    )
    database.trials.append(
        {
            "status": TrialStatus.RUNNING.value,
            "fidelity": int(Fidelity.FINALIST),
            "phase_id": PhaseName.DEEP.value,
            "resource": {"normalized_cost_reserved": 160.5},
        }
    )

    runner._reconcile_comparison_outcome(
        database,
        baseline,
        TrialOutcome(
            TrialStatus.CORRECTNESS_FAILURE,
            trial_id=18,
            score=None,
            resource_summary={},
        ),
    )

    assert runner._active_comparison_reservations(database) == []
    assert runner._budget_admission_decision(database, cheap).allowed


def test_comparison_reservation_is_idempotent_durable_and_auditable(tmp_path) -> None:
    runner, _database, baseline, layer = _deep_runner(tmp_path, phase_budget=321.0)
    durable_baseline = replace(baseline, parent_trial_id=None)
    durable_layer = replace(layer, parent_trial_id=None)
    runner.optimizer.queue.clear()
    runner.optimizer.queue.extend([durable_baseline, durable_layer])
    path = tmp_path / "reservation.sqlite3"
    with StudyDatabase(path) as database:
        database.create_study(
            study_id=runner.study_id,
            name="POST42 reservation",
            config={},
            config_fingerprint="config",
        )
        first_admission = runner._budget_admission_decision(
            database, durable_baseline
        )
        second_admission = runner._budget_admission_decision(
            database, durable_baseline
        )
        assert first_admission.allowed and second_admission.allowed
        reservations = database.list_comparison_reservations(runner.study_id)
        assert len(reservations) == 1
        first = reservations[0]
        assert first["remaining_reserved_cost"] == pytest.approx(321.0)

        # Use an FK-valid proposed trial when binding the baseline member.
        trial_id = database.propose_trial(
            runner.study_id,
            replace(baseline, parent_trial_id=None),
            "baseline-proposal",
            phase_id=PhaseName.DEEP.value,
            metadata={
                "candidate_fingerprint": runner._candidate_fingerprint(
                    durable_baseline
                ),
                "configuration_fingerprint": "baseline-proposal",
            },
        )
        runner._bind_comparison_member(
            database,
            durable_baseline,
            trial_id,
            first_admission.required_cost,
        )
        database.start_trial(runner.study_id, trial_id)
        database.finish_trial(
            runner.study_id,
            trial_id,
            TrialOutcome(
                TrialStatus.CORRECTNESS_FAILURE,
                trial_id=trial_id,
                error_class="synthetic",
                error_message="synthetic correctness failure",
            ),
        )
        reconciliation = runner._reconcile_comparison_reservations(database)
        assert reconciliation == {
            "examined": 1,
            "completed_members": 0,
            "released": 1,
        }
        _reservation, blocked_plan = runner._ensure_comparison_reservation(
            database, durable_baseline
        )
        assert blocked_plan is not None and not blocked_plan.feasible
        assert "terminal reservation state=released" in " ".join(
            blocked_plan.reasons
        )

    with StudyDatabase(path) as resumed:
        released = resumed.list_comparison_reservations(
            runner.study_id, states={"released"}
        )
        assert len(released) == 1
        assert [member["state"] for member in released[0]["members"]] == [
            "invalid",
            "released",
        ]


def test_generation_specialist_lineage_survives_two_promotions(tmp_path) -> None:
    optimizer = _optimizer(tmp_path)
    optimizer.validator = SimpleNamespace(
        validate=lambda _candidate: SimpleNamespace(valid=True)
    )
    baseline_f0 = Candidate(
        dict(optimizer.config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.SMOKE
    )
    specialist_f0 = Candidate(
        {**optimizer.config.baseline, "split_mode": "row"},
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    optimizer.observe(
        baseline_f0,
        TrialOutcome(
            TrialStatus.PROMOTED,
            trial_id=1,
            score=1.0,
            resource_summary=_fresh_resource(
                objective_summary={"generation_tps": 10.0, "prompt_tps": 20.0, "ttfr_ms": 100.0}
            ),
        ),
    )
    optimizer.observe(
        specialist_f0,
        TrialOutcome(
            TrialStatus.PROMOTED,
            trial_id=5,
            score=0.9,
            resource_summary=_fresh_resource(
                objective_summary={"generation_tps": 12.0, "prompt_tps": 10.0, "ttfr_ms": 200.0}
            ),
        ),
    )
    specialist_f1 = next(
        candidate
        for candidate in optimizer.queue
        if candidate.parent_trial_id == 5 and candidate.fidelity is Fidelity.CORE
    )
    assert specialist_f1.reason is ProposalReason.PARETO_DIVERSIFICATION
    assert optimizer.strategic_lineage(specialist_f1)["lane"] == "generation_tps"

    baseline_f1 = next(
        candidate
        for candidate in optimizer.queue
        if candidate.parent_trial_id == 1 and candidate.fidelity is Fidelity.CORE
    )
    optimizer.observe(
        baseline_f1,
        TrialOutcome(
            TrialStatus.PROMOTED,
            trial_id=17,
            score=1.0,
            resource_summary=_fresh_resource(
                objective_summary={"generation_tps": 10.5, "prompt_tps": 21.0, "ttfr_ms": 95.0}
            ),
        ),
    )
    optimizer.observe(
        specialist_f1,
        TrialOutcome(
            TrialStatus.PROMOTED,
            trial_id=15,
            score=0.92,
            resource_summary=_fresh_resource(
                objective_summary={"generation_tps": 13.0, "prompt_tps": 11.0, "ttfr_ms": 190.0}
            ),
        ),
    )
    specialist_f2 = next(
        candidate
        for candidate in optimizer.queue
        if candidate.parent_trial_id == 15 and candidate.fidelity is Fidelity.EXTENDED
    )
    lineage = optimizer.strategic_lineage(specialist_f2)
    assert specialist_f2.reason is ProposalReason.PARETO_DIVERSIFICATION
    assert lineage["lane"] == "generation_tps"
    assert lineage["generation"] >= 2
    restored = _optimizer(tmp_path)
    restored.validator = optimizer.validator
    restored.load_state_dict(optimizer.state_dict())
    assert restored.strategic_lineage(specialist_f2) == lineage
