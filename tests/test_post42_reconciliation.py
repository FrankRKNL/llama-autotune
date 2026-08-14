from __future__ import annotations

from pathlib import Path

import pytest

from llama_autotune.cli import build_parser
from llama_autotune.config.loader import config_fingerprint
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyPaths, StudyRunner
from llama_autotune.types import Candidate, Fidelity, ProposalReason, TrialOutcome, TrialStatus
from tests.helpers import make_config


def _runner(tmp_path: Path, *, study_id: str = "post42-reconcile"):
    config = make_config(tmp_path / "model.gguf")
    paths = StudyPaths(tmp_path / "study")
    paths.root.mkdir()
    paths.trials.mkdir()
    runner = object.__new__(StudyRunner)
    runner.study_id = study_id
    runner.config = config
    runner.paths = paths
    runner.phase = PhaseName.DEEP
    runner.phase_policy = PHASE_POLICIES[PhaseName.DEEP]
    runner.discovery = {}
    runner.current_environment = None
    return runner, config, paths


def test_reconciliation_is_idempotent_for_unchanged_raw_evidence(tmp_path) -> None:
    runner, config, paths = _runner(tmp_path)
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id=runner.study_id,
            name="POST42 reconciliation",
            config=config.to_dict(),
            config_fingerprint=config_fingerprint(config),
        )
        first = runner.reconcile_derived_state(database)
        second = runner.reconcile_derived_state(database)
        rows = database.connection.execute(
            "SELECT * FROM reconciliation_runs WHERE study_id=?",
            (runner.study_id,),
        ).fetchall()

    assert first["status"] == "completed"
    assert not first["idempotent_replay"]
    assert second["status"] == "completed"
    assert second["idempotent_replay"]
    assert second["source_fingerprint"] == first["source_fingerprint"]
    assert len(rows) == 1


def test_failed_reconciliation_row_is_restartable(tmp_path) -> None:
    runner, config, paths = _runner(tmp_path, study_id="post42-retry")
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id=runner.study_id,
            name="POST42 retry",
            config=config.to_dict(),
            config_fingerprint=config_fingerprint(config),
        )
        started = database.begin_reconciliation(
            runner.study_id,
            protocol="post42-test",
            source_fingerprint="same-source",
        )
        database.finish_reconciliation(
            runner.study_id,
            int(started["id"]),
            status="failed",
            report={"error": "injected"},
        )
        restarted = database.begin_reconciliation(
            runner.study_id,
            protocol="post42-test",
            source_fingerprint="same-source",
        )

    assert int(restarted["id"]) == int(started["id"])
    assert restarted["status"] == "running"
    assert restarted["completed_at"] is None


def test_effective_cost_overlay_is_authoritative_for_runner_budget(tmp_path) -> None:
    runner, config, paths = _runner(tmp_path, study_id="post42-cost-overlay")
    candidate = Candidate(
        dict(config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )
    with StudyDatabase(paths.database) as database:
        database.create_study(
            study_id=runner.study_id,
            name="POST42 cost overlay",
            config=config.to_dict(),
            config_fingerprint=config_fingerprint(config),
        )
        trial_id = database.propose_trial(
            runner.study_id,
            candidate,
            "candidate",
            phase_id=PhaseName.QUICK.value,
        )
        database.finish_trial(
            runner.study_id,
            trial_id,
            TrialOutcome(
                status=TrialStatus.COMPLETED,
                trial_id=trial_id,
                score=1.0,
                resource_summary={"normalized_cost_actual": 1.0},
            ),
        )
        assert runner._effective_normalized_cost_consumed(database) == pytest.approx(1.0)
        database.record_trial_cost_accounting(
            runner.study_id,
            trial_id=trial_id,
            phase_id=PhaseName.QUICK.value,
            protocol="physical-protocol-token-cost-v2",
            event_key="overlay-1",
            basis="test",
            logical_evidence_cost=1.0,
            physical_compute_cost=7.5,
            avoided_compute_cost=0.0,
            observed=False,
            evidence={"legacy_preserved": True},
        )
        assert runner._effective_normalized_cost_consumed(database) == pytest.approx(7.5)
        assert runner._effective_normalized_cost_consumed(
            database, phase_id=PhaseName.QUICK.value
        ) == pytest.approx(7.5)


def test_cli_exposes_safe_reconciliation_and_budget_extension_commands() -> None:
    parser = build_parser()
    reconcile = parser.parse_args(
        ["reconcile-study", "--study-dir", "study", "--output-copy", "copy"]
    )
    assert reconcile.command == "reconcile-study"
    assert not reconcile.apply_in_place
    extension = parser.parse_args(
        [
            "extend-budget",
            "--study-dir",
            "study",
            "--scope",
            "phase",
            "--phase",
            "deep",
            "--amount",
            "100",
            "--reason",
            "scientific comparison reserve",
        ]
    )
    assert extension.command == "extend-budget"
    assert extension.amount == pytest.approx(100.0)
