from __future__ import annotations

import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from helpers import capabilities, make_config, fixture_path

from llama_autotune.analysis.pareto import pareto_front
from llama_autotune.analysis.scoring import score_confidence
from llama_autotune.analysis.statistics import summarize
from llama_autotune.config.schema import WarmStartSettings
from llama_autotune.optimizer.ordered_search import OrderedExplorer
from llama_autotune.optimizer.promotion import ConfidenceScore, should_prune
from llama_autotune.optimizer.racing import RacingOptimizer
from llama_autotune.optimizer.schedule import build_candidate_schedule
from llama_autotune.optimizer.warm_start import load_warm_start_candidates
from llama_autotune.search_space.constraints import CandidateValidator
from llama_autotune.search_space.schema import (
    ParameterKind,
    ParameterSpec,
    SearchSpace,
    build_search_space,
)
from llama_autotune.simulator.harness import (
    SyntheticCandidate,
    SyntheticSurface,
    run_simulation,
)
from llama_autotune.phases import PhaseName
from llama_autotune.storage.database import StudyDatabase
from llama_autotune.study import StudyRunner
from llama_autotune.types import (
    Candidate,
    Fidelity,
    ProposalReason,
    TrialOutcome,
    TrialStatus,
    Workload,
    WorkloadMetrics,
)
from llama_autotune.util import atomic_write_json


class OptimizerTests(unittest.TestCase):
    def test_ordered_search_confirms_regression_and_outward_probes(self) -> None:
        explorer = OrderedExplorer(tuple(range(0, 6)), confirmations=2)
        first = explorer.propose(start=0)
        assert first is not None
        self.assertEqual(first.value, 0)
        explorer.observe(0, 10.0)
        second = explorer.propose()
        assert second is not None
        self.assertEqual(second.value, 1)
        explorer.observe(1, 12.0)
        third = explorer.propose()
        assert third is not None
        self.assertEqual(third.value, 2)
        explorer.observe(2, 14.0)
        fourth = explorer.propose()
        assert fourth is not None
        self.assertEqual(fourth.value, 3)
        explorer.observe(3, 12.0)
        confirmation = explorer.propose()
        assert confirmation is not None
        self.assertEqual((confirmation.value, confirmation.reason), (3, "regression-confirmation"))
        explorer.observe(3, 12.2)
        outward = explorer.propose()
        assert outward is not None
        self.assertEqual((outward.value, outward.reason), (4, "outward-probe"))

    def test_confidence_pruning_waits_for_repetitions(self) -> None:
        incumbent = ConfidenceScore(1.0, 0.98, 1.02, 3)
        weak_once = ConfidenceScore(0.8, 0.7, 0.9, 1)
        weak_confirmed = ConfidenceScore(0.8, 0.75, 0.9, 2)
        self.assertFalse(
            should_prune(weak_once, incumbent, practical_fraction=0.01, minimum_repetitions=2)
        )
        self.assertTrue(
            should_prune(
                weak_confirmed,
                incumbent,
                practical_fraction=0.01,
                minimum_repetitions=2,
            )
        )

    def test_static_rejections_do_not_advance_anchor_schedule(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        runtime = capabilities()
        space = build_search_space(config, runtime)
        optimizer = RacingOptimizer(
            config,
            space,
            CandidateValidator(config, runtime, space),
        )
        optimizer.observe(
            Candidate(dict(config.baseline), ProposalReason.RANDOM_EXPLORATION),
            TrialOutcome(TrialStatus.STATICALLY_INVALID, trial_id=1),
        )
        self.assertEqual(optimizer.trials_since_anchor, 0)
        optimizer.observe(
            Candidate(dict(config.baseline), ProposalReason.BASELINE),
            TrialOutcome(TrialStatus.OOM, trial_id=2),
        )
        self.assertEqual(optimizer.trials_since_anchor, 1)

    def test_statistics_and_pareto(self) -> None:
        summary = summarize([1, 2, 2, 3], bootstrap_samples=200)
        self.assertEqual(summary.median, 2)
        points = [(1, 1), (2, 0), (0, 2), (1.5, 1.5)]
        front = pareto_front(points, (lambda p: p[0], lambda p: p[1]))
        self.assertIn((2, 0), front)
        self.assertIn((0, 2), front)
        self.assertIn((1.5, 1.5), front)
        self.assertNotIn((1, 1), front)

    def test_simulator_recovers_optimum_region(self) -> None:
        result = run_simulation(trials=80, seed=42)
        self.assertTrue(result.recovered_optimum_region)
        self.assertGreaterEqual(result.adaptive_best, result.random_best)
        self.assertLess(
            result.adaptive_expensive_evaluations,
            result.exhaustive_expensive_evaluations,
        )
        self.assertGreaterEqual(result.pareto_points, 2)

    def test_simulator_exposes_failures_fidelity_and_drift(self) -> None:
        surface = SyntheticSurface()
        self.assertEqual(
            surface.evaluate(
                SyntheticCandidate("tensor", 5, gpu_count=1),
                fidelity=0,
                step=0,
                rng=None,
            ).status,
            "invalid",
        )
        self.assertEqual(
            surface.evaluate(
                SyntheticCandidate("tensor", 12),
                fidelity=0,
                step=0,
                rng=None,
            ).status,
            "oom",
        )
        early = surface.evaluate(
            SyntheticCandidate("tensor", 7),
            fidelity=3,
            step=0,
            rng=None,
        )
        late = surface.evaluate(
            SyntheticCandidate("tensor", 7),
            fidelity=3,
            step=100,
            rng=None,
        )
        assert early.score is not None
        assert late.score is not None
        self.assertGreater(float(early.score), float(late.score))
        self.assertGreater(early.normalized_cost, 1)

    def test_score_confidence_uses_persisted_run_values(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        metric = WorkloadMetrics(
            workload="short",
            prompt_tokens_requested=1024,
            generation_tps=50,
            prompt_tps=1000,
            ttfr_ms=20,
            correctness_passed=True,
            raw={
                "selected_benchmark": {
                    "tg_req_throughput": {"mean": 50, "values": [48, 50, 52]},
                    "pp_req_throughput": {"mean": 1000, "values": [960, 1000, 1040]},
                    "ttfr": {"mean": 20, "values": [20.8, 20.0, 19.2]},
                }
            },
        )
        confidence = score_confidence(
            [metric], config.workloads, baseline={metric.workload: metric}, seed=7
        )
        self.assertEqual(confidence.repetitions, 3)
        self.assertLessEqual(confidence.low, confidence.median)
        self.assertGreaterEqual(confidence.high, confidence.median)

    def test_racing_prunes_with_confidence_and_roundtrips_state(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        runtime = capabilities()
        space = build_search_space(config, runtime)
        optimizer = RacingOptimizer(
            config,
            space,
            CandidateValidator(config, runtime, space),
        )
        first = Candidate(dict(config.baseline), ProposalReason.BASELINE, fidelity=Fidelity.CORE)
        strong = TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=1,
            score=1.0,
            resource_summary={
                "score_confidence": {
                    "median": 1.0,
                    "low": 0.98,
                    "high": 1.02,
                    "repetitions": 2,
                }
            },
        )
        optimizer.observe(first, strong)
        self.assertEqual(strong.status, TrialStatus.PROMOTED)
        weak = TrialOutcome(
            status=TrialStatus.COMPLETED,
            trial_id=2,
            score=0.8,
            resource_summary={
                "score_confidence": {
                    "median": 0.8,
                    "low": 0.75,
                    "high": 0.85,
                    "repetitions": 2,
                }
            },
        )
        optimizer.observe(
            Candidate(
                {**config.baseline, "batch_size": 1024},
                ProposalReason.RANDOM_EXPLORATION,
                fidelity=Fidelity.CORE,
            ),
            weak,
        )
        self.assertEqual(weak.status, TrialStatus.PRUNED)

        state = optimizer.state_dict()
        restored = RacingOptimizer(
            config,
            space,
            CandidateValidator(config, runtime, space),
        )
        restored.load_state_dict(state)
        self.assertEqual(restored.state_dict(), state)

    def test_deterministic_failed_branches_satisfy_early_stop_coverage(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        values = ((0,), (1,), (0, 1), (1, 0), (0, 1, 2), (0, 1, 2, 3), (3, 2, 1, 0))
        runner = StudyRunner.__new__(StudyRunner)
        runner.config = config
        runner.study_id = "study"
        runner.phase = PhaseName.STANDARD
        runner.search_space = SearchSpace(
            (
                ParameterSpec("gpu_subset", ParameterKind.CATEGORICAL, values),
                ParameterSpec(
                    "flash_attention",
                    ParameterKind.CATEGORICAL,
                    ("auto", "on", "off"),
                ),
            )
        )
        from llama_autotune.optimizer.racing import strategic_gpu_subsets

        required = strategic_gpu_subsets(values, config.baseline.get("hip_visible_devices"))
        with tempfile.TemporaryDirectory() as temporary:
            with StudyDatabase(Path(temporary) / "study.sqlite3") as database:
                database.create_study(
                    study_id="study", name="Study", config={}, config_fingerprint="abc"
                )
                database.ensure_phase("study", PhaseName.QUICK)
                for index, subset in enumerate(required):
                    reason = (
                        ProposalReason.OOM_RETRY
                        if index % 2 == 0
                        else ProposalReason.BRANCH_SEED
                    )
                    candidate = Candidate(
                        {"gpu_subset": subset}, reason, fidelity=Fidelity.SMOKE
                    )
                    trial_id = database.propose_trial(
                        "study", candidate, f"fp-{index}", phase_id="quick"
                    )
                    database.finish_trial(
                        "study",
                        trial_id,
                        TrialOutcome(
                            status=TrialStatus.OOM if index % 2 == 0 else TrialStatus.INFEASIBLE,
                            trial_id=trial_id,
                        ),
                    )
                self.assertFalse(runner._important_branches_unexplored(database))

    def test_candidate_schedule_defers_expensive_gate_until_after_regular_rounds(self) -> None:
        schedule = build_candidate_schedule(
            candidate_fingerprint="candidate",
            trial_id=1,
            workload_missing_indices={
                "short": [0, 1],
                "small": [0, 1],
                "sentinel": [0],
            },
            seed=42,
            schedule_reason="optimizer-trial",
            deferred_workload_fingerprints={"sentinel"},
        )
        self.assertEqual(schedule[-1].workload_definition_fingerprint, "sentinel")
        self.assertEqual(schedule[-1].randomization_block, 2)
        self.assertTrue(
            all(
                item.workload_definition_fingerprint != "sentinel"
                for item in schedule[:-1]
            )
        )
        self.assertEqual(
            sorted(item.randomization_block for item in schedule[:-1]),
            [0, 0, 1, 1],
        )

    def test_restored_queue_compacts_redundant_cartesian_branch_seeds(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        runtime = capabilities()
        host = {"gpu": {"devices": [{}, {}, {}, {}]}}
        space = build_search_space(config, runtime, host)
        optimizer = RacingOptimizer(config, space, CandidateValidator(config, runtime, space))
        branch_before = [
            item for item in optimizer.queue if item.reason == ProposalReason.BRANCH_SEED
        ]
        self.assertGreater(len(branch_before), 0)
        # Simulate a durable QUICK result that establishes layer as the best split mode.
        winner = Candidate(
            space.normalize({**config.baseline, "gpu_subset": (0, 1), "split_mode": "layer"}),
            ProposalReason.BRANCH_SEED,
            fidelity=Fidelity.SMOKE,
        )
        optimizer.completed.append(
            (winner, TrialOutcome(TrialStatus.PROMOTED, trial_id=99, score=2.0))
        )
        # Add deliberately redundant Cartesian seeds to prove compaction is selective.
        for subset in ((0, 1), (1, 0), (2, 3)):
            for mode in ("layer", "row", "tensor"):
                optimizer.queue.append(
                    Candidate(
                        space.normalize(
                            {
                                **config.baseline,
                                "gpu_subset": subset,
                                "split_mode": mode,
                                "tensor_split": [1.0] * len(subset),
                            }
                        ),
                        ProposalReason.BRANCH_SEED,
                    )
                )
        before = sum(item.reason == ProposalReason.BRANCH_SEED for item in optimizer.queue)
        result = optimizer.compact_pending_branch_seeds()
        after = sum(item.reason == ProposalReason.BRANCH_SEED for item in optimizer.queue)
        self.assertEqual(result["before"], before)
        self.assertEqual(result["after"], after)
        self.assertLess(after, before)
        self.assertEqual(result["preferred_split_mode"], "layer")

    def test_racing_turns_ordered_observations_into_conditional_neighbors(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        runtime = capabilities()
        space = build_search_space(config, runtime)
        optimizer = RacingOptimizer(
            config,
            space,
            CandidateValidator(config, runtime, space),
        )
        optimizer.queue.clear()
        candidate = Candidate(
            {
                **config.baseline,
                "mtp_enabled": True,
                "spec_type": "draft-mtp",
            },
            ProposalReason.CONSERVATIVE_BASELINE,
            fidelity=Fidelity.SMOKE,
        )
        optimizer.observe(
            candidate,
            TrialOutcome(TrialStatus.COMPLETED, trial_id=10, score=1.0),
        )
        ordered = [
            item
            for item in optimizer.queue
            if item.reason
            in {
                ProposalReason.ORDERED_NEIGHBOR,
                ProposalReason.OUTWARD_PROBE,
                ProposalReason.REGRESSION_VERIFICATION,
            }
        ]
        self.assertEqual(len(ordered), 1)
        changed = {
            key
            for key, value in ordered[0].parameters.items()
            if candidate.parameters.get(key) != value
        }
        self.assertEqual(len(changed), 1)

    def test_random_search_mutates_a_parent_instead_of_replaying_it(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        space = build_search_space(config, capabilities())
        sampled = space.sample(random.Random(42), dict(config.baseline))
        self.assertNotEqual(sampled, config.baseline)

    def test_empirical_oom_model_rejects_only_dominated_batch_points(self) -> None:
        config = make_config(fixture_path("/tmp/model.gguf"))
        runtime = capabilities()
        space = build_search_space(config, runtime)
        validator = CandidateValidator(config, runtime, space)
        optimizer = RacingOptimizer(config, space, validator)
        failed = Candidate(
            {**config.baseline, "batch_size": 4096, "ubatch_size": 512},
            ProposalReason.RANDOM_EXPLORATION,
        )
        optimizer.observe(
            failed,
            TrialOutcome(status=TrialStatus.OOM, trial_id=9),
        )
        retry = Candidate(
            dict(failed.parameters),
            ProposalReason.OOM_RETRY,
        )
        optimizer.observe(
            retry,
            TrialOutcome(status=TrialStatus.OOM, trial_id=10),
        )
        dominated = Candidate(
            {**config.baseline, "batch_size": 8192, "ubatch_size": 1024},
            ProposalReason.RANDOM_EXPLORATION,
        )
        smaller = Candidate(
            {**config.baseline, "batch_size": 2048, "ubatch_size": 256},
            ProposalReason.RANDOM_EXPLORATION,
        )
        self.assertFalse(
            validator.memory_precheck(dominated, optimizer.empirical_memory_model).valid
        )
        self.assertTrue(validator.memory_precheck(smaller, optimizer.empirical_memory_model).valid)

    def test_cross_model_warm_start_loads_only_validated_priors(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            previous = Path(temporary) / "previous"
            previous.mkdir()
            atomic_write_json(
                previous / "discovery.json",
                {
                    "environment_fingerprint": "old-env",
                    "host": {"gpu": {"backend": "rocm"}},
                    "model": {
                        "summary": {
                            "architecture": "qwen",
                            "block_count": 32,
                            "file_type": 2,
                        }
                    },
                },
            )
            base_config = make_config(fixture_path("/tmp/model.gguf"))
            with StudyDatabase(previous / "study.sqlite3") as database:
                database.create_study(
                    study_id="old",
                    name="old",
                    config=base_config.to_dict(),
                    config_fingerprint="old-config",
                )
                parameters = {
                    **base_config.baseline,
                    "mtp_enabled": True,
                    "spec_type": "draft-mtp",
                }
                trial_id = database.propose_trial(
                    "old",
                    Candidate(parameters, ProposalReason.BASELINE),
                    "old-candidate",
                )
                database.start_trial("old", trial_id)
                database.finish_trial(
                    "old",
                    trial_id,
                    TrialOutcome(
                        TrialStatus.COMPLETED,
                        trial_id=trial_id,
                        score=1.2,
                        qualified=True,
                    ),
                )
            config = replace(
                base_config,
                warm_start=WarmStartSettings(
                    enabled=True,
                    study_dirs=(previous,),
                    max_candidates=2,
                ),
            )
            runtime = capabilities()
            space = build_search_space(config, runtime)
            validator = CandidateValidator(config, runtime, space)
            candidates, evidence = load_warm_start_candidates(
                config,
                {
                    "host": {"gpu": {"backend": "rocm"}},
                    "model": {
                        "summary": {
                            "architecture": "qwen",
                            "block_count": 32,
                            "file_type": 2,
                        }
                    },
                },
                validator,
            )
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0].reason, ProposalReason.HISTORICAL_PRIOR)
            self.assertEqual(len(evidence["accepted"]), 1)

    def test_anchor_drift_schedules_finalist_regression_checks(self) -> None:
        base = make_config(fixture_path("/tmp/model.gguf"))
        config = replace(
            base,
            optimizer=replace(base.optimizer, max_anchor_drift_percent=2.0),
        )
        runtime = capabilities()
        space = build_search_space(config, runtime)
        optimizer = RacingOptimizer(
            config,
            space,
            CandidateValidator(config, runtime, space),
        )
        optimizer.observe(
            Candidate(dict(config.baseline), ProposalReason.BASELINE),
            TrialOutcome(TrialStatus.COMPLETED, trial_id=1, score=1.0),
        )
        optimizer.observe(
            Candidate(
                {
                    **config.baseline,
                    "batch_size": 4096,
                    "mtp_enabled": True,
                    "spec_type": "draft-mtp",
                },
                ProposalReason.FINALIST_CONFIRMATION,
                fidelity=Fidelity.FINALIST,
            ),
            TrialOutcome(TrialStatus.COMPLETED, trial_id=2, score=1.1),
        )
        anchor = TrialOutcome(TrialStatus.COMPLETED, trial_id=3, score=0.9)
        optimizer.observe(
            Candidate(dict(config.baseline), ProposalReason.DRIFT_ANCHOR),
            anchor,
        )
        self.assertTrue(anchor.resource_summary["anchor_drift"]["exceeds_threshold"])
        self.assertTrue(
            any(
                candidate.reason == ProposalReason.REGRESSION_VERIFICATION
                for candidate in optimizer.finalist_pool
            )
        )


if __name__ == "__main__":
    unittest.main()

class SequentialPruningTests(unittest.TestCase):
    @staticmethod
    def _workload(name: str, weight: float = 0.5) -> Workload:
        return Workload(
            name=name,
            prompt_tokens=1024,
            generation_tokens=128,
            weight=weight,
            min_fidelity=Fidelity.SMOKE,
            content_profile="english",
        )

    @staticmethod
    def _metric(
        name: str,
        *,
        generation: float,
        prompt: float,
        latency: float,
        repetitions: int,
    ) -> WorkloadMetrics:
        return WorkloadMetrics(
            workload=name,
            prompt_tokens_requested=1024,
            generation_tps=generation,
            prompt_tps=prompt,
            ttfr_ms=latency,
            correctness_passed=True,
            raw={
                "selected_benchmark": {
                    "tg_req_throughput": {"values": [generation] * repetitions},
                    "pp_req_throughput": {"values": [prompt] * repetitions},
                    "ttfr": {"values": [latency] * repetitions},
                }
            },
        )

    def test_catastrophic_full_round_prunes_before_minimum_repetitions(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_sequential_prune

        workloads = (self._workload("a"), self._workload("b"))
        incumbent = [
            self._metric(w.name, generation=40, prompt=1000, latency=100, repetitions=1)
            for w in workloads
        ]
        candidate = [
            self._metric(w.name, generation=20, prompt=500, latency=120, repetitions=1)
            for w in workloads
        ]
        decision = evaluate_sequential_prune(
            candidate_metrics=candidate,
            incumbent_metrics=incumbent,
            workloads=workloads,
            baseline={m.workload: m for m in incumbent},
            candidate_repetitions={w.name: 1 for w in workloads},
            incumbent_repetitions={w.name: 1 for w in workloads},
            minimum_repetitions=2,
            practical_fraction=0.01,
            preserve_diversity=True,
            latency_metric="ttfr_ms",
            seed=1,
        )
        self.assertTrue(decision.prune)
        self.assertEqual(decision.mode, "catastrophic-one-round")

    def test_catastrophic_prune_is_vetoed_by_latency_advantage(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_sequential_prune

        workload = self._workload("a", 1.0)
        incumbent = self._metric("a", generation=40, prompt=1000, latency=100, repetitions=1)
        candidate = self._metric("a", generation=20, prompt=500, latency=80, repetitions=1)
        decision = evaluate_sequential_prune(
            candidate_metrics=[candidate],
            incumbent_metrics=[incumbent],
            workloads=[workload],
            baseline={"a": incumbent},
            candidate_repetitions={"a": 1},
            incumbent_repetitions={"a": 1},
            minimum_repetitions=2,
            practical_fraction=0.01,
            preserve_diversity=True,
            latency_metric="ttfr_ms",
            seed=2,
        )
        self.assertFalse(decision.prune)

    def test_deferred_gate_skips_materially_pareto_dominated_candidate(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_deferred_gate_admission

        workloads = (self._workload("a"), self._workload("b"))
        incumbent = [
            self._metric(w.name, generation=50, prompt=1400, latency=100, repetitions=1)
            for w in workloads
        ]
        candidate = [
            self._metric(w.name, generation=25, prompt=900, latency=130, repetitions=1)
            for w in workloads
        ]
        decision = evaluate_deferred_gate_admission(
            candidate_metrics=candidate,
            incumbent_metrics=incumbent,
            workloads=workloads,
            practical_fraction=0.01,
            latency_metric="ttfr_ms",
        )
        self.assertFalse(decision.run)
        self.assertGreaterEqual(decision.margin_fraction, 0.05)

    def test_deferred_gate_runs_when_candidate_has_real_tradeoff(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_deferred_gate_admission

        workload = self._workload("a", 1.0)
        incumbent = self._metric("a", generation=50, prompt=1400, latency=100, repetitions=1)
        candidate = self._metric("a", generation=65, prompt=700, latency=150, repetitions=1)
        decision = evaluate_deferred_gate_admission(
            candidate_metrics=[candidate],
            incumbent_metrics=[incumbent],
            workloads=[workload],
            practical_fraction=0.01,
            latency_metric="ttfr_ms",
        )
        self.assertTrue(decision.run)
        self.assertIn("generation_tps", decision.reason)

    def test_confidence_prune_after_minimum_balanced_repetitions(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_sequential_prune

        workloads = (self._workload("a"), self._workload("b"))
        incumbent = [
            self._metric(w.name, generation=40, prompt=1000, latency=100, repetitions=2)
            for w in workloads
        ]
        candidate = [
            self._metric(w.name, generation=30, prompt=800, latency=120, repetitions=2)
            for w in workloads
        ]
        decision = evaluate_sequential_prune(
            candidate_metrics=candidate,
            incumbent_metrics=incumbent,
            workloads=workloads,
            baseline={m.workload: m for m in incumbent},
            candidate_repetitions={w.name: 2 for w in workloads},
            incumbent_repetitions={w.name: 2 for w in workloads},
            minimum_repetitions=2,
            practical_fraction=0.01,
            preserve_diversity=True,
            latency_metric="ttfr_ms",
            seed=3,
        )
        self.assertTrue(decision.prune)
        self.assertEqual(decision.mode, "confidence-bound")
        self.assertIsNotNone(decision.candidate_confidence)

    def test_diversity_win_vetoes_composite_prune(self) -> None:
        from llama_autotune.optimizer.sequential import evaluate_sequential_prune

        workloads = (self._workload("heavy", 0.9), self._workload("special", 0.1))
        incumbent = [
            self._metric("heavy", generation=40, prompt=1000, latency=100, repetitions=2),
            self._metric("special", generation=40, prompt=1000, latency=100, repetitions=2),
        ]
        candidate = [
            self._metric("heavy", generation=16, prompt=400, latency=180, repetitions=2),
            self._metric("special", generation=60, prompt=1400, latency=70, repetitions=2),
        ]
        decision = evaluate_sequential_prune(
            candidate_metrics=candidate,
            incumbent_metrics=incumbent,
            workloads=workloads,
            baseline={m.workload: m for m in incumbent},
            candidate_repetitions={w.name: 2 for w in workloads},
            incumbent_repetitions={w.name: 2 for w in workloads},
            minimum_repetitions=2,
            practical_fraction=0.01,
            preserve_diversity=True,
            latency_metric="ttfr_ms",
            seed=4,
        )
        self.assertFalse(decision.prune)
        self.assertEqual(decision.mode, "diversity-rescue")
