from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from llama_autotune.analysis.scoring import (
    MissingBaselineEvidence,
    SCORE_PROTOCOL,
    score_metrics,
)
from llama_autotune.errors import (
    EffectiveStateMismatch,
    EndpointTransportError,
    VerificationError,
)
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.optimizer.schedule import ScheduledExecution
from llama_autotune.phases import PHASE_POLICIES, PhaseName
from llama_autotune.runtime.endpoint import EndpointClient
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import (
    StudyPaths,
    StudyRunner,
    _application_source_provenance,
    _failure_outcome,
)
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    Workload,
    WorkloadMetrics,
)
from tests.helpers import capabilities, make_config


def _metric(generation_tps: float) -> WorkloadMetrics:
    return WorkloadMetrics(
        workload="short",
        prompt_tokens_requested=1024,
        generation_tps=generation_tps,
        prompt_tps=generation_tps * 2,
        ttfr_ms=1000 / generation_tps,
        correctness_passed=True,
        raw={},
    )


def _runner(tmp_path: Path) -> StudyRunner:
    config = make_config(tmp_path / "model.gguf")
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
    runner.discovery = {"chat_template_policy": {"effective_mode": "embedded"}}
    runner.optimizer = RacingOptimizer(
        config,
        space,
        CandidateValidator(config, runtime, space),
    )
    runner.best_score = None
    runner.no_improvement = 0
    return runner


def _create_database(path: Path, runner: StudyRunner) -> StudyDatabase:
    database = StudyDatabase(path)
    database.create_study(
        study_id=runner.study_id,
        name="Study",
        config=runner.config.to_dict(),
        config_fingerprint="config",
    )
    return database


def _persist_success(
    database: StudyDatabase,
    runner: StudyRunner,
    candidate: Candidate,
    metric: WorkloadMetrics,
    *,
    candidate_fingerprint: str | None = None,
) -> int:
    trial_id = database.propose_trial(
        runner.study_id,
        candidate,
        candidate_fingerprint or runner._candidate_fingerprint(candidate),
        phase_id="quick",
    )
    database.start_trial(runner.study_id, trial_id)
    database.finish_trial(
        runner.study_id,
        trial_id,
        TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=trial_id,
            score=1.0,
            metrics=[metric],
            resource_summary={
                "score_components": {"short": 1.0},
                "score_confidence": {
                    "median": 1.0,
                    "low": 1.0,
                    "high": 1.0,
                    "repetitions": 1,
                    "protocol": "legacy-self-normalized",
                },
            },
        ),
    )
    return trial_id


def test_relative_score_fails_closed_without_baseline() -> None:
    workloads = (
        Workload(
            "short",
            1024,
            64,
            1.0,
            Fidelity.SMOKE,
            "english",
        ),
    )
    with pytest.raises(MissingBaselineEvidence, match="short:workload"):
        score_metrics([_metric(50.0)], workloads)

    scored = score_metrics(
        [_metric(100.0)],
        workloads,
        baseline={"short": _metric(50.0)},
    )
    assert scored.score == pytest.approx(2.0)


def test_branch_seed_with_canonical_runtime_identity_establishes_baseline(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    branch_seed = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        _persist_success(database, runner, branch_seed, _metric(50.0))
        baseline = runner._baseline_metrics(database)
        sentinel = runner._sentinel_decision(
            database,
            branch_seed,
            candidate_fingerprint=runner._candidate_fingerprint(branch_seed),
        )

    assert runner._is_canonical_baseline(branch_seed)
    assert baseline is not None
    assert baseline["short"].generation_tps == 50.0
    assert "baseline" in sentinel.reasons


def test_baseline_metrics_are_scoped_to_candidate_fidelity(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    baseline_f0 = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )
    baseline_f1 = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.CORE,
    )
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        _persist_success(database, runner, baseline_f0, _metric(50.0))
        _persist_success(database, runner, baseline_f1, _metric(40.0))

        f0 = runner._baseline_metrics(database, candidate=baseline_f0)
        f1 = runner._baseline_metrics(database, candidate=baseline_f1)
        with pytest.raises(MissingBaselineEvidence, match="baseline fidelity is ambiguous"):
            runner._baseline_metrics(database)

    assert f0 is not None
    assert f1 is not None
    assert f0["short"].generation_tps == 50.0
    assert f1["short"].generation_tps == 40.0


def test_reconcile_rescores_each_fidelity_against_its_own_baseline(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    baseline_f0 = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )
    faster_f0 = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    baseline_f1 = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.CORE,
    )
    faster_f1 = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.PROMOTION,
        fidelity=Fidelity.CORE,
    )
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        baseline_f0_id = _persist_success(database, runner, baseline_f0, _metric(50.0))
        faster_f0_id = _persist_success(database, runner, faster_f0, _metric(100.0))
        baseline_f1_id = _persist_success(database, runner, baseline_f1, _metric(40.0))
        faster_f1_id = _persist_success(database, runner, faster_f1, _metric(60.0))

        runner._reconcile_optimizer(database)
        rows = {int(row["id"]): row for row in database.list_trials(runner.study_id)}

    assert rows[baseline_f0_id]["score"] == pytest.approx(1.0)
    assert rows[faster_f0_id]["score"] == pytest.approx(2.0)
    assert rows[baseline_f1_id]["score"] == pytest.approx(1.0)
    assert rows[faster_f1_id]["score"] == pytest.approx(1.5)


def test_legacy_baseline_fingerprint_is_rebuilt_from_persisted_parameters(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    legacy_baseline = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BASELINE,
        fidelity=Fidelity.SMOKE,
    )
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        _persist_success(
            database,
            runner,
            legacy_baseline,
            _metric(50.0),
            candidate_fingerprint="legacy-pre-alias-normalization-fingerprint",
        )
        baseline = runner._baseline_metrics(database)

    assert baseline is not None
    assert baseline["short"].generation_tps == 50.0


def test_reconcile_recomputes_corrupt_scores_and_rebuilds_optimizer_evidence(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    baseline_candidate = Candidate(
        dict(runner.config.baseline),
        ProposalReason.BRANCH_SEED,
        fidelity=Fidelity.SMOKE,
    )
    faster_candidate = Candidate(
        {**runner.config.baseline, "batch_size": 4096},
        ProposalReason.ADAPTIVE_REFINEMENT,
        fidelity=Fidelity.SMOKE,
    )
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        _persist_success(database, runner, baseline_candidate, _metric(50.0))
        faster_id = _persist_success(database, runner, faster_candidate, _metric(100.0))

        runner._reconcile_optimizer(database)

        migrated = next(
            row for row in database.list_trials(runner.study_id) if int(row["id"]) == faster_id
        )

    assert migrated["score"] == pytest.approx(2.0)
    assert migrated["resource"]["score_protocol"] == SCORE_PROTOCOL
    assert migrated["resource"]["score_confidence"]["derived_score_migrated"] is True
    assert len(list(tmp_path.glob("study.sqlite3.backup-derived-score-*"))) == 1
    migration = json.loads(
        (runner.paths.root / "derived-score-migration.json").read_text(encoding="utf-8")
    )
    assert migration["sqlite_online_backup"].startswith("../study.sqlite3.backup-")
    assert migration["migration_application_provenance"]["source_tree_fingerprint"]


def test_application_provenance_contains_per_file_hash_manifest() -> None:
    provenance = _application_source_provenance()

    assert provenance["application_version"]
    assert provenance["source_tree_fingerprint"]
    assert provenance["source_file_count"] == len(provenance["source_files"])
    assert provenance["source_files"]["study.py"]["sha256"]


def test_already_admitted_pending_trial_bypasses_new_work_budget_gate(
    tmp_path: Path,
) -> None:
    runner = _runner(tmp_path)
    candidate = Candidate(dict(runner.config.baseline), ProposalReason.BASELINE)
    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        database.ensure_phase(runner.study_id, PhaseName.QUICK)
        trial_id = database.propose_trial(
            runner.study_id,
            candidate,
            runner._candidate_fingerprint(candidate),
            phase_id="quick",
        )
        pending = deque([(candidate, trial_id)])
        assert not runner._pending_trial_was_already_admitted(database, pending)

        database.ensure_phase_schedule(
            runner.study_id,
            "quick",
            [
                ScheduledExecution(
                    randomization_block=0,
                    sequence_position=0,
                    candidate_fingerprint=runner._candidate_fingerprint(candidate),
                    workload_definition_fingerprint="short",
                    repetition_index=0,
                    schedule_reason="optimizer-trial",
                    seed=42,
                    trial_id=trial_id,
                )
            ],
        )
        assert runner._pending_trial_was_already_admitted(database, pending)


def test_only_successful_scored_trials_advance_convergence(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner._update_convergence(
        TrialOutcome(status=TrialStatus.HTTP_FAILURE, score=None)
    )
    runner._update_convergence(
        TrialOutcome(status=TrialStatus.CLEANUP_FAILURE, score=9.0)
    )
    assert runner.best_score is None
    assert runner.no_improvement == 0

    runner._update_convergence(
        TrialOutcome(status=TrialStatus.COMPLETED, score=1.0)
    )
    runner._update_convergence(
        TrialOutcome(status=TrialStatus.EXTERNALLY_INTERRUPTED, score=2.0)
    )
    assert runner.best_score == 1.0
    assert runner.no_improvement == 0

    runner._update_convergence(
        TrialOutcome(status=TrialStatus.COMPLETED, score=0.9)
    )
    assert runner.no_improvement == 1


def test_early_stopping_minimum_counts_only_informative_trials(tmp_path: Path) -> None:
    runner = _runner(tmp_path)
    runner.no_improvement = 1
    runner._phase_budget = lambda: SimpleNamespace(  # type: ignore[method-assign]
        early_stopping=SimpleNamespace(
            enabled=True,
            minimum_trials=2,
            patience_trials=1,
        )
    )
    runner._important_branches_unexplored = (  # type: ignore[method-assign]
        lambda _database: False
    )

    with _create_database(tmp_path / "study.sqlite3", runner) as database:
        for index in range(3):
            failed = Candidate(
                {**runner.config.baseline, "batch_size": 256 + index * 256},
                ProposalReason.ADAPTIVE_REFINEMENT,
                fidelity=Fidelity.SMOKE,
            )
            trial_id = database.propose_trial(
                runner.study_id,
                failed,
                runner._candidate_fingerprint(failed),
                phase_id="quick",
            )
            database.start_trial(runner.study_id, trial_id)
            database.finish_trial(
                runner.study_id,
                trial_id,
                TrialOutcome(status=TrialStatus.HTTP_FAILURE, score=None),
            )

        assert not runner._early_stopping_reached(database)

        first = Candidate(
            dict(runner.config.baseline),
            ProposalReason.BASELINE,
            fidelity=Fidelity.SMOKE,
        )
        _persist_success(database, runner, first, _metric(50.0))
        assert not runner._early_stopping_reached(database)

        second = Candidate(
            {**runner.config.baseline, "batch_size": 4096},
            ProposalReason.ADAPTIVE_REFINEMENT,
            fidelity=Fidelity.SMOKE,
        )
        # The second informative row is a same-lane tie. Under post26 patience is
        # reconstructed from durable comparable evidence rather than a manually
        # assigned cross-lane scalar.
        _persist_success(database, runner, second, _metric(50.0))
        assert runner._early_stopping_reached(database)


def test_transport_policy_and_internal_failures_are_distinct() -> None:
    assert (
        _failure_outcome(EndpointTransportError("/v1/models: HTTP 500"), "").status
        is TrialStatus.HTTP_FAILURE
    )
    assert (
        _failure_outcome(EffectiveStateMismatch("wrong effective context"), "").status
        is TrialStatus.POLICY_INELIGIBLE
    )
    assert (
        _failure_outcome(VerificationError("corrupt persisted schedule"), "").status
        is TrialStatus.INTERNAL_ERROR
    )
    assert (
        _failure_outcome(RuntimeError("programming defect"), "").status
        is TrialStatus.INTERNAL_ERROR
    )


def test_models_http_failure_is_not_deterministic_candidate_evidence() -> None:
    client = EndpointClient("http://endpoint")
    client.wait_ready = lambda *args, **kwargs: {}  # type: ignore[method-assign]
    client.request_json = (  # type: ignore[method-assign]
        lambda method, path, payload=None: (500, {"error": "temporary"})
    )
    with pytest.raises(EndpointTransportError, match="HTTP 500"):
        client.verify(alias="model", context_size=262144)


def test_request_network_failure_is_transport_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    client = EndpointClient("http://endpoint")

    def fail_request(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("connection reset")

    monkeypatch.setattr(urllib.request, "urlopen", fail_request)
    with pytest.raises(EndpointTransportError, match="transport failed"):
        client.request_json("GET", "/health")


def test_correctness_http_failure_is_transport_evidence() -> None:
    client = EndpointClient("http://endpoint")
    client.request_json = (  # type: ignore[method-assign]
        lambda method, path, payload=None: (500, {"error": "temporary"})
    )

    with pytest.raises(EndpointTransportError, match="chat completion failed"):
        client.correctness_sentinel(model="model", seed=1)


def test_template_measurement_http_failure_is_transport_evidence() -> None:
    client = EndpointClient("http://endpoint")

    def response(method: str, path: str, payload: object = None) -> tuple[int, object]:
        if path == "/apply-template":
            return 404, {"error": "unsupported"}
        if path == "/tokenize":
            return 200, {"tokens": [1]}
        return 500, {"error": "temporary"}

    client.request_json = response  # type: ignore[method-assign]
    with pytest.raises(EndpointTransportError, match="HTTP 500"):
        client.measure_chat_template_overhead(model="model")
