from __future__ import annotations

from dataclasses import replace

import pytest

from llama_autotune.benchmark.protocol_cost import BenchmarkProtocolContract
from llama_autotune.cli import _phase_budget_planning
from llama_autotune.config.schema import PhaseBudgetSettings
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.optimizer.sentinel import SentinelDecision
from llama_autotune.progress import format_progress, progress_snapshot
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason
from tests.helpers import make_config


def _quick_config(tmp_path, *, phase_budget: float = 0.0, study_budget: float = 10.0):
    config = make_config(tmp_path / "model.gguf")
    return replace(
        config,
        study=replace(config.study, normalized_cost_budget=study_budget),
        phases={
            PhaseName.QUICK.value: PhaseBudgetSettings(
                normalized_cost_budget=phase_budget,
            )
        },
    )


def _protocol_contracts(config):
    contracts = {
        workload.name: BenchmarkProtocolContract(
            protocol="post42-test-resolved-protocol-v1",
            main_warmup_runs=0,
        )
        for workload in config.workloads
    }
    contracts["long-context-sentinel"] = BenchmarkProtocolContract(
        protocol="post42-test-resolved-sentinel-protocol-v1",
        main_warmup_runs=0,
    )
    return contracts


def test_static_planner_refuses_false_precision_without_resolved_protocol_contracts(
    tmp_path,
) -> None:
    planning = _phase_budget_planning(_quick_config(tmp_path, phase_budget=10.0))
    quick = planning["phases"][PhaseName.QUICK.value]

    assert quick["physical_cost_complete"] is False
    assert quick["baseline_only_required_physical_cost"] is None
    assert quick["baseline_only_feasible"] is None
    assert quick["baseline_challenger_required_physical_cost"] is None
    assert quick["baseline_challenger_scientific_feasible"] is None
    assert "exact tokenizer/chat-template protocol contracts" in str(
        quick["physical_cost_unavailable_reason"]
    )


def test_static_planner_distinguishes_orphan_baseline_from_scientific_comparison(
    tmp_path,
) -> None:
    unconstrained = _quick_config(tmp_path)
    first = _phase_budget_planning(
        unconstrained,
        protocol_contracts=_protocol_contracts(unconstrained),
    )["phases"][PhaseName.QUICK.value]
    baseline_cost = float(first["baseline_only_required_physical_cost"])
    comparison_cost = float(first["baseline_challenger_required_physical_cost"])
    assert comparison_cost > baseline_cost
    budget = (baseline_cost + comparison_cost) / 2.0
    constrained = _quick_config(tmp_path, phase_budget=budget)

    quick = _phase_budget_planning(
        constrained,
        protocol_contracts=_protocol_contracts(constrained),
    )["phases"][PhaseName.QUICK.value]

    assert quick["physical_cost_complete"] is True
    assert quick["baseline_only_feasible"] is True
    assert quick["baseline_challenger_scientific_feasible"] is False
    assert quick["baseline_challenger_candidate_count"] == 2
    assert quick["baseline_challenger_mandatory_overhead_physical_cost"] > 0
    assert "orphan full-fidelity result" in " ".join(quick["warnings"])


def test_existing_study_static_planning_is_informational_and_uses_extensions(tmp_path) -> None:
    base = _quick_config(tmp_path, phase_budget=1.0, study_budget=20.0)
    planning = _phase_budget_planning(
        base,
        protocol_contracts=_protocol_contracts(base),
        phase_budget_extensions={PhaseName.QUICK.value: 2.5},
        informational_only=True,
    )
    quick = planning["phases"][PhaseName.QUICK.value]

    assert planning["ok"] is True
    assert planning["blocking"] is False
    assert planning["informational_only"] is True
    assert planning["static_plan_ok"] is False
    assert quick["configured_normalized_cost_budget"] == pytest.approx(1.0)
    assert quick["normalized_cost_budget_extension"] == pytest.approx(2.5)
    assert quick["effective_normalized_cost_budget"] == pytest.approx(3.5)
    assert quick["scientific_purpose_feasible"] is False


def test_progress_and_runner_budget_status_include_durable_extensions(tmp_path) -> None:
    config = _quick_config(tmp_path, phase_budget=10.0, study_budget=20.0)
    paths = StudyPaths(tmp_path / "study")
    paths.root.mkdir()
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id="post42-extension-status",
            name="POST42 extension status",
            config=config.to_dict(),
            config_fingerprint="config",
        )
        database.activate_phase("post42-extension-status", PhaseName.QUICK)
        database.grant_budget_extension(
            "post42-extension-status",
            extension_key="phase-plus-four",
            scope="phase",
            phase_id=PhaseName.QUICK.value,
            amount=4.0,
            protocol="post42-test-budget-extension-v1",
            reason="make a comparison possible",
        )
        database.grant_budget_extension(
            "post42-extension-status",
            extension_key="study-plus-seven",
            scope="study",
            phase_id=None,
            amount=7.0,
            protocol="post42-test-budget-extension-v1",
            reason="make a comparison possible",
        )
        database.record_study_event(
            "post42-extension-status",
            "phase_comparison_feasibility_evaluated",
            {
                "phase": PhaseName.QUICK.value,
                "comparison_fidelity": 1,
                "phase_budget_extension": 4.0,
                "study_budget_extension": 7.0,
                "scientific_purpose_feasible": True,
            },
        )

        runner = object.__new__(StudyRunner)
        runner.study_id = "post42-extension-status"
        runner.config = config
        runner.phase = PhaseName.QUICK
        runner.paths = paths
        runner.phase_policy = PHASE_POLICIES[PhaseName.QUICK]
        budget = runner._budget_summary(
            database=database,
            normalized_cost=3.0,
            active_runtime_seconds=1.0,
        )

    snapshot = progress_snapshot(paths, config, include_runtime=False)

    assert runner._effective_study_normalized_cost_budget() == pytest.approx(27.0)
    assert runner._effective_phase_normalized_cost_budget() == pytest.approx(14.0)
    assert budget["normalized_cost_budget_extension"] == pytest.approx(7.0)
    assert budget["effective_normalized_cost_budget"] == pytest.approx(27.0)
    assert budget["phase_normalized_cost_budget_extension"] == pytest.approx(4.0)
    assert budget["phase_effective_normalized_cost_budget"] == pytest.approx(14.0)
    assert snapshot["study_effective_normalized_cost_budget"] == pytest.approx(27.0)
    assert snapshot["phase_effective_normalized_cost_budget"] == pytest.approx(14.0)
    assert snapshot["phase_comparison_feasibility"][
        "scientific_purpose_feasible"
    ] is True
    rendered = format_progress(snapshot)
    assert "verlenging +4" in rendered
    assert "Vergelijkingsplan:     haalbaar (F1)" in rendered


def test_dry_run_reports_environment_budget_and_comparison_feasibility(tmp_path) -> None:
    paths = StudyPaths(tmp_path / "dry-run-study")
    paths.root.mkdir()

    candidate = Candidate(
        {"split_mode": "tensor"},
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )

    class Optimizer:
        def propose(self, *, max_fidelity, remaining_normalized_cost):
            assert max_fidelity == PHASE_POLICIES[PhaseName.DEEP].max_fidelity
            assert remaining_normalized_cost == pytest.approx(123.0)
            return candidate

    runner = object.__new__(StudyRunner)
    runner.paths = paths
    runner.study_id = "dry-run-study"
    runner.phase = PhaseName.DEEP
    runner.phase_policy = PHASE_POLICIES[PhaseName.DEEP]
    runner.dry_run = True
    runner.optimizer = Optimizer()
    runner.current_environment = None
    runner._validate_environment = lambda: {
        "environment_fingerprint_validation": {
            "compatibility": "stored-config-schema-normalized"
        }
    }
    runner._activate_benchy = lambda _environment: None
    runner._remaining_phase_normalized_cost = lambda _database: 123.0
    runner._remaining_study_normalized_cost = lambda _database: 456.0
    runner._phase_comparison_feasibility = lambda _database: {
        "scientific_purpose_feasible": True,
        "comparison_fidelity": 3,
    }
    sentinel_decision = SentinelDecision(
        run=True,
        reasons=("new_incumbent",),
        branch_fingerprint="branch",
    )
    runner._sentinel_decision = lambda *_args, **_kwargs: sentinel_decision
    runner._candidate_fingerprint = lambda _candidate: "candidate"

    def incremental_cost(_database, _candidate, *, sentinel_run):
        assert sentinel_run is True
        return 7.0, 0.5, 9.0

    runner._incremental_candidate_cost = incremental_cost
    runner.preview = lambda _candidate: {"candidate": {"split_mode": "tensor"}}

    result = runner.run()

    assert result["dry_run"] is True
    assert result["phase"] == PhaseName.DEEP.value
    assert result["remaining_phase_physical_cost"] == pytest.approx(123.0)
    assert result["remaining_study_physical_cost"] == pytest.approx(456.0)
    assert result["candidate_incremental_physical_cost"] == pytest.approx(7.5)
    assert result["candidate_base_incremental_physical_cost"] == pytest.approx(7.0)
    assert result["candidate_sentinel_incremental_physical_cost"] == pytest.approx(0.5)
    assert result["candidate_planned_full_physical_cost"] == pytest.approx(9.0)
    assert result["candidate_sentinel_decision"] == {
        "run": True,
        "reasons": ["new_incumbent"],
    }
    assert result["phase_comparison_feasibility"][
        "scientific_purpose_feasible"
    ] is True
    assert result["environment_fingerprint_validation"]["compatibility"] == (
        "stored-config-schema-normalized"
    )


def test_progress_marks_comparison_snapshot_stale_after_budget_extension(tmp_path) -> None:
    config = _quick_config(tmp_path, phase_budget=10.0, study_budget=20.0)
    paths = StudyPaths(tmp_path / "study-stale")
    paths.root.mkdir()
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id="post42-stale-status",
            name="POST42 stale status",
            config=config.to_dict(),
            config_fingerprint="config",
        )
        database.activate_phase("post42-stale-status", PhaseName.QUICK)
        database.record_study_event(
            "post42-stale-status",
            "phase_comparison_feasibility_evaluated",
            {
                "phase": PhaseName.QUICK.value,
                "comparison_fidelity": 1,
                "phase_budget_extension": 0.0,
                "study_budget_extension": 0.0,
                "scientific_purpose_feasible": False,
            },
        )
        database.grant_budget_extension(
            "post42-stale-status",
            extension_key="phase-after-snapshot",
            scope="phase",
            phase_id=PhaseName.QUICK.value,
            amount=4.0,
            protocol="post42-test-budget-extension-v1",
            reason="change feasibility inputs",
        )

    snapshot = progress_snapshot(paths, config, include_runtime=False)

    assert snapshot["phase_comparison_feasibility"]["budget_snapshot_current"] is False
    assert "verouderd na budgetwijziging" in format_progress(snapshot)
