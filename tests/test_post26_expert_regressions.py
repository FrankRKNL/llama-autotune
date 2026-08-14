from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from llama_autotune.config.schema import EarlyStoppingSettings, PhaseBudgetSettings
from llama_autotune.optimizer.ordered_search import OrderedExplorer
from llama_autotune.optimizer.racing import (
    RacingOptimizer,
    expected_comparison_signature,
)
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    RuntimeCapabilities,
    TrialOutcome,
    TrialStatus,
)
from tests.helpers import capabilities, make_config


def _optimizer(tmp_path: Path) -> RacingOptimizer:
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




def _mtp_optimizer(tmp_path: Path) -> RacingOptimizer:
    config = make_config(tmp_path / "model.gguf")
    base = capabilities()
    flags = set(base.flags)
    flags.update(
        {
            "--spec-draft-n-max",
            "--spec-draft-p-split",
            "--spec-draft-n-min",
            "--spec-draft-p-min",
        }
    )
    runtime = RuntimeCapabilities(
        version_text=base.version_text,
        help_text=base.help_text,
        device_text=base.device_text,
        flags=frozenset(flags),
        aliases=base.aliases,
        enum_values=base.enum_values,
    )
    space = build_search_space(config, runtime)
    optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
    optimizer.queue.clear()
    optimizer.finalist_pool.clear()
    optimizer.seen.clear()
    optimizer.completed.clear()
    optimizer.observed_trial_ids.clear()
    return optimizer


def _runner(tmp_path: Path) -> StudyRunner:
    config = make_config(tmp_path / "model.gguf")
    quick = PhaseBudgetSettings(
        early_stopping=EarlyStoppingSettings(
            enabled=True,
            minimum_trials=3,
            patience_trials=2,
            minimum_relative_improvement=0.0,
        )
    )
    config = replace(config, phases={PhaseName.QUICK.value: quick})
    runtime = capabilities()
    space = build_search_space(config, runtime)
    runner = StudyRunner.__new__(StudyRunner)
    runner.config = config
    runner.search_space = space
    runner.study_id = "study"
    runner.paths = StudyPaths(tmp_path / "study-root")
    runner.paths.root.mkdir(parents=True, exist_ok=True)
    runner.phase = PhaseName.QUICK
    runner.phase_policy = PHASE_POLICIES[PhaseName.QUICK]
    runner.optimizer = RacingOptimizer(
        config,
        space,
        CandidateValidator(config, runtime, space),
    )
    runner.best_score = None
    runner.no_improvement = 0
    runner.best_score_by_evidence = {}
    runner.no_improvement_by_evidence = {}
    return runner


def _database(path: Path, runner: StudyRunner) -> StudyDatabase:
    database = StudyDatabase(path)
    database.create_study(
        study_id=runner.study_id,
        name="Study",
        config=runner.config.to_dict(),
        config_fingerprint="config",
    )
    return database


def _persist_score(
    database: StudyDatabase,
    runner: StudyRunner,
    *,
    fidelity: Fidelity,
    score: float,
    batch_size: int,
    diagnostic_only: bool = False,
    qualified: bool = False,
) -> int:
    candidate = Candidate(
        {**runner.config.baseline, "batch_size": batch_size},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=fidelity,
        diagnostic_only=diagnostic_only,
    )
    trial_id = database.propose_trial(
        runner.study_id,
        candidate,
        runner._candidate_fingerprint(candidate),
        phase_id=PhaseName.QUICK.value,
    )
    database.start_trial(runner.study_id, trial_id)
    database.finish_trial(
        runner.study_id,
        trial_id,
        TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=trial_id,
            score=score,
            qualified=qualified,
            resource_summary={},
        ),
    )
    return trial_id


def test_early_stop_uses_highest_fidelity_lane_with_enough_evidence(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    # Keep this test focused on convergence-lane semantics rather than branch coverage.
    runner._important_branches_unexplored = lambda _database: False  # type: ignore[method-assign]

    with _database(tmp_path / "study.sqlite3", runner) as database:
        # F0 is fully stagnant and would have opened post25's global max() patience gate.
        for index, score in enumerate((1.0, 1.0, 1.0), start=1):
            _persist_score(
                database,
                runner,
                fidelity=Fidelity.SMOKE,
                score=score,
                batch_size=256 * index,
            )

        # F1 has the same minimum amount of comparable evidence but is still improving.
        for index, score in enumerate((1.0, 1.10, 1.20), start=1):
            _persist_score(
                database,
                runner,
                fidelity=Fidelity.CORE,
                score=score,
                batch_size=2048 + 256 * index,
            )

        assert runner._early_stopping_reached(database) is False

        # Once the higher-fidelity lane itself reaches patience, stopping is legal.
        for index, score in enumerate((1.20, 1.20), start=1):
            _persist_score(
                database,
                runner,
                fidelity=Fidelity.CORE,
                score=score,
                batch_size=4096 + 256 * index,
            )
        assert runner._early_stopping_reached(database) is True


def test_ordered_explorer_requires_confirmed_comparison_before_learned_refinement(
    tmp_path: Path,
) -> None:
    optimizer = _optimizer(tmp_path)
    explorer = OrderedExplorer(
        (256, 512, 1024, 2048, 4096, 8192),
        practical_fraction=0.01,
        confirmations=optimizer.config.optimizer.ordered_confirmation_runs,
        lower_bound=256,
        upper_bound=8192,
        quantum=256,
    )

    explorer.observe(2048, 1.0)
    state = optimizer._ordered_comparison_state(explorer)
    assert state["comparison_ready"] is False
    assert state["status"] == "observed"
    assert state["confirmation_value"] is None

    explorer.observe(4096, 1.10)
    state = optimizer._ordered_comparison_state(explorer)
    assert state["comparison_ready"] is False
    assert state["confirmation_value"] in {2048, 4096}

    explorer.observe(2048, 1.0)
    state = optimizer._ordered_comparison_state(explorer)
    assert state["comparison_ready"] is False
    assert state["confirmation_value"] == 4096

    explorer.observe(4096, 1.10)
    state = optimizer._ordered_comparison_state(explorer)
    assert state["comparison_ready"] is True
    assert state["confirmation_value"] is None


def test_adaptive_summary_does_not_call_single_observation_learned(tmp_path: Path) -> None:
    optimizer = _optimizer(tmp_path)
    explorer = OrderedExplorer(
        (256, 512, 1024, 2048, 4096),
        practical_fraction=0.01,
        confirmations=2,
        lower_bound=256,
        upper_bound=4096,
        quantum=256,
    )
    explorer.observe(2048, 1.02)
    optimizer.ordered_explorers["slice"] = explorer
    optimizer.ordered_metadata["slice"] = {
        "parameter": "batch_size",
        "lane": "balanced",
    }

    summary = optimizer.adaptive_search_summary()
    dimension = summary["dimensions"][0]
    assert summary["protocol"] == "adaptive-coordinate-search-v3"
    assert dimension["comparison_ready"] is False
    assert dimension["best_status"] == "observed"
    assert dimension["next"]["reason"] == "evidence-neighbor"


def test_multi_parameter_child_does_not_pollute_one_dimensional_explorer(
    tmp_path: Path,
) -> None:
    optimizer = _optimizer(tmp_path)
    parent = Candidate(
        {**optimizer.config.baseline, "batch_size": 4096, "ubatch_size": 512},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    parent_outcome = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=1,
        score=1.0,
        resource_summary={"objective_summary": {"generation_tps": 40.0}},
    )
    optimizer.completed.append((parent, parent_outcome))

    child = Candidate(
        {**parent.parameters, "batch_size": 8192, "ubatch_size": 256},
        ProposalReason.ADAPTIVE_INTERACTION,
        parent_trial_id=1,
        fidelity=Fidelity.SMOKE,
    )
    child_outcome = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=2,
        score=1.20,
        resource_summary={"objective_summary": {"generation_tps": 50.0}},
    )

    optimizer._observe_ordered(child, child_outcome, enqueue=False)
    assert optimizer.ordered_explorers == {}


def test_mtp_coordinate_learning_requires_verified_mtp_evidence(tmp_path: Path) -> None:
    optimizer = _mtp_optimizer(tmp_path)
    parent = Candidate(
        {
            **optimizer.config.baseline,
            "spec_type": "draft-mtp",
            "mtp_draft_tokens": 6,
            "mtp_p_split": 0.1,
        },
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    parent_outcome = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=1,
        score=1.0,
        resource_summary={
            "objective_summary": {"generation_tps": 40.0},
            "mtp_evidence": {"verified": True, "acceptance_ratio": 0.8},
        },
    )
    optimizer.completed.append((parent, parent_outcome))
    child = replace(
        parent,
        parameters={**parent.parameters, "mtp_draft_tokens": 8},
        parent_trial_id=1,
    )

    unverified = TrialOutcome(
        TrialStatus.COMPLETED,
        trial_id=2,
        score=1.15,
        resource_summary={
            "objective_summary": {"generation_tps": 50.0},
            "mtp_evidence": {"verified": False, "acceptance_ratio": None},
        },
    )
    optimizer._observe_ordered(child, unverified, enqueue=False)
    assert optimizer.ordered_explorers == {}

    verified = replace(
        unverified,
        trial_id=3,
        resource_summary={
            "objective_summary": {"generation_tps": 50.0},
            "mtp_evidence": {"verified": True, "acceptance_ratio": 0.85},
        },
    )
    optimizer._observe_ordered(child, verified, enqueue=False)
    assert optimizer.ordered_explorers
    summary = optimizer.adaptive_search_summary()
    assert summary["dimensions"][0]["parameter"] == "mtp_draft_tokens"
    assert summary["dimensions"][0]["lane"] == "generation_tps"


def test_diagnostic_only_trials_do_not_satisfy_convergence_gate(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner._important_branches_unexplored = lambda _database: False  # type: ignore[method-assign]

    with _database(tmp_path / "study.sqlite3", runner) as database:
        for index in range(3):
            _persist_score(
                database,
                runner,
                fidelity=Fidelity.SMOKE,
                score=1.0,
                batch_size=256 * (index + 1),
                diagnostic_only=True,
            )
        assert runner._early_stopping_reached(database) is False
        assert runner._phase_informative_count(database) == 0

        for index in range(3):
            _persist_score(
                database,
                runner,
                fidelity=Fidelity.SMOKE,
                score=1.0,
                batch_size=2048 + 256 * index,
            )
        assert runner._early_stopping_reached(database) is True


def test_incumbent_child_sentinel_is_scoped_to_parent_comparison_lane(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.config = replace(
        runner.config,
        study=replace(runner.config.study, normalized_cost_budget=1000.0),
        long_context_sentinel=replace(
            runner.config.long_context_sentinel,
            run_for_incumbent_child=True,
            run_for_baseline=False,
            run_for_first_candidate_in_branch=False,
            run_every_n_completed_trials=0,
            run_for_new_incumbent=False,
            run_before_promotion_to_fidelity=99,
        ),
    )
    runner.optimizer.config = runner.config

    with _database(tmp_path / "study.sqlite3", runner) as database:
        parent_id = _persist_score(
            database,
            runner,
            fidelity=Fidelity.SMOKE,
            score=1.20,
            batch_size=4096,
            qualified=True,
        )
        _persist_score(
            database,
            runner,
            fidelity=Fidelity.SMOKE,
            score=1.10,
            batch_size=2048,
            qualified=True,
        )
        # A numerically larger score in another fidelity must not steal incumbent
        # identity from the parent's own comparison lane.
        _persist_score(
            database,
            runner,
            fidelity=Fidelity.CORE,
            score=5.0,
            batch_size=8192,
            qualified=True,
        )
        child = Candidate(
            {**runner.config.baseline, "batch_size": 4096},
            ProposalReason.PROMOTION,
            parent_trial_id=parent_id,
            fidelity=Fidelity.CORE,
        )
        decision = runner._sentinel_decision(
            database,
            child,
            candidate_fingerprint=runner._candidate_fingerprint(child),
        )

    assert "incumbent-child" in decision.reasons


def test_comparison_signature_already_includes_workload_weight(tmp_path: Path) -> None:
    config = make_config(tmp_path / "model.gguf")
    changed_workloads = tuple(
        replace(
            workload,
            weight=(
                workload.weight + 0.125
                if workload.name == "short"
                else workload.weight
            ),
        )
        for workload in config.workloads
    )
    changed = replace(config, workloads=changed_workloads)

    assert expected_comparison_signature(config, Fidelity.SMOKE) != expected_comparison_signature(
        changed, Fidelity.SMOKE
    )
