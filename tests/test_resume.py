from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from helpers import capabilities, make_config, fixture_path

from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import build_search_space
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyRunner
from llama_autotune.types import Fidelity, TrialOutcome, TrialStatus, WorkloadMetrics
from llama_autotune.util import json_fingerprint


def _optimizer() -> RacingOptimizer:
    config = make_config(fixture_path("/tmp/model.gguf"))
    runtime = capabilities()
    search_space = build_search_space(config, runtime)
    return RacingOptimizer(
        config,
        search_space,
        CandidateValidator(config, runtime, search_space),
    )


class ResumeFailureInjectionTests(unittest.TestCase):
    def test_crash_after_proposal_commit_reuses_same_trial_id(self) -> None:
        stale_optimizer = _optimizer()
        stale_state = stale_optimizer.state_dict()
        proposed = stale_optimizer.propose()
        self.assertIsNotNone(proposed)
        assert proposed is not None

        with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                trial_id = database.propose_trial(
                    "study",
                    proposed,
                    json_fingerprint(proposed.canonical_parameters()),
                )

                recovered = _optimizer()
                recovered.load_state_dict(stale_state)
                runner = StudyRunner.__new__(StudyRunner)
                runner.study_id = "study"
                runner.optimizer = recovered
                runner._reconcile_optimizer(database)

                self.assertEqual(runner._pending_trials(database), [(proposed, trial_id)])
                outcome = TrialOutcome(
                    TrialStatus.STATICALLY_INVALID,
                    trial_id=trial_id,
                )
                database.finish_trial("study", trial_id, outcome)
                recovered.observe(proposed, outcome)

                following = recovered.propose()
                self.assertTrue(
                    following is None
                    or following.canonical_parameters() != proposed.canonical_parameters()
                    or following.fidelity != proposed.fidelity
                    or following.reason != proposed.reason
                )

    def test_crash_after_result_commit_replays_promotion_once(self) -> None:
        stale_optimizer = _optimizer()
        stale_state = stale_optimizer.state_dict()
        completed = stale_optimizer.propose()
        self.assertIsNotNone(completed)
        assert completed is not None

        with tempfile.TemporaryDirectory() as temporary:  # noqa: SIM117
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study",
                    name="Study",
                    config={},
                    config_fingerprint="abc",
                )
                trial_id = database.propose_trial(
                    "study",
                    completed,
                    json_fingerprint(completed.canonical_parameters()),
                )
                database.start_trial("study", trial_id)
                database.finish_trial(
                    "study",
                    trial_id,
                    TrialOutcome(
                        TrialStatus.COMPLETED,
                        trial_id=trial_id,
                        score=1.0,
                        metrics=[
                            WorkloadMetrics(
                                workload="short",
                                prompt_tokens_requested=1024,
                                prompt_tps=1000.0,
                                generation_tps=50.0,
                                ttfr_ms=100.0,
                                correctness_passed=True,
                                raw={},
                            )
                        ],
                    ),
                )

                recovered = _optimizer()
                recovered.load_state_dict(stale_state)
                runner = StudyRunner.__new__(StudyRunner)
                runner.study_id = "study"
                runner.optimizer = recovered

                runner._reconcile_optimizer(database)
                queue_after_first_replay = list(recovered.queue)
                runner._reconcile_optimizer(database)

                self.assertIn(trial_id, recovered.observed_trial_ids)
                self.assertEqual(list(recovered.queue), queue_after_first_replay)
                promotions = [
                    candidate
                    for candidate in recovered.queue
                    if candidate.parent_trial_id == trial_id and candidate.fidelity == Fidelity.CORE
                ]
                self.assertEqual(len(promotions), 1)
                self.assertEqual(
                    database.list_trials("study")[0]["status"],
                    TrialStatus.PROMOTED.value,
                )


if __name__ == "__main__":
    unittest.main()
