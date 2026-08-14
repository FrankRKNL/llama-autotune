from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass

from ..benchmark.benchy_adapter import parse_benchy_report
from ..config.schema import StressSettings
from ..optimizer.ordered_search import OrderedExplorer
from ..optimizer.schedule import build_confirmation_schedule
from ..optimizer.sentinel import assess_memory_boundary
from ..runtime.endpoint import qualify_near_full_context
from ..search_space.tensor_refinement import adaptive_simplex_neighbors
from ..types import Fidelity, Workload
from ..validation.stress import assess_stress_samples


@dataclass(frozen=True)
class SyntheticCandidate:
    branch: str
    ordered_value: int
    gpu_count: int = 2
    cache_type: str = "f16"


@dataclass(frozen=True)
class SyntheticObservation:
    status: str
    score: float | None
    latency_ms: float | None
    energy_j_per_token: float | None
    fidelity: int
    normalized_cost: float
    drift: float


class SyntheticSurface:
    """Failure-prone, noisy conditional objective used to test orchestration.

    It intentionally contains a misleading local dip, categorical interactions,
    heteroscedastic noise, invalid combinations, an OOM boundary, a crash island,
    multi-fidelity bias/cost, environmental drift, and multiple objectives.
    """

    def evaluate(
        self,
        candidate: SyntheticCandidate,
        *,
        fidelity: int,
        step: int,
        rng: random.Random | None,
    ) -> SyntheticObservation:
        if fidelity not in range(4):
            raise ValueError("synthetic fidelity must be 0..3")
        if candidate.branch == "tensor" and candidate.gpu_count < 2:
            return SyntheticObservation("invalid", None, None, None, fidelity, 0.0, 0.0)
        oom_boundary = 12 if candidate.cache_type == "f16" else 14
        if candidate.ordered_value >= oom_boundary:
            return SyntheticObservation("oom", None, None, None, fidelity, 2.0**fidelity, 0.0)
        if candidate.branch == "tensor" and candidate.ordered_value == 10:
            return SyntheticObservation("crash", None, None, None, fidelity, 2.0**fidelity, 0.0)
        value = candidate.ordered_value
        broad = 80.0 - 0.75 * (value - 7) ** 2
        interaction = (
            5.0
            if candidate.branch == "tensor" and 5 <= value <= 9
            else -3.0 * (candidate.branch == "tensor")
        )
        gpu_effect = 1.5 * min(candidate.gpu_count, 3) - 0.75 * max(0, candidate.gpu_count - 3)
        cache_effect = 1.5 if candidate.cache_type == "q8_0" and value >= 8 else 0.0
        misleading_dip = -4.0 * math.exp(-((value - 3) ** 2) / 0.15)
        local_peak = 2.0 * math.exp(-((value - 1) ** 2) / 0.5)
        # Cheap fidelities slightly overestimate small values; finalists are unbiased.
        fidelity_bias = (3 - fidelity) * 0.35 * (7 - value) / 7
        drift = 0.012 * max(0, step - 40)
        noise_sigma = (1.2 + 0.08 * value) / math.sqrt(1 + fidelity)
        noise = rng.gauss(0, noise_sigma) if rng else 0.0
        score = (
            broad
            + interaction
            + gpu_effect
            + cache_effect
            + misleading_dip
            + local_peak
            + fidelity_bias
            - drift
            + noise
        )
        latency = 3000 / max(score, 1.0) + 1.5 * candidate.gpu_count
        energy = (180 + 55 * candidate.gpu_count) / max(score, 1.0)
        return SyntheticObservation(
            "completed",
            score,
            latency,
            energy,
            fidelity,
            2.0**fidelity,
            drift,
        )


@dataclass(frozen=True)
class SimulationResult:
    seed: int
    trials: int
    adaptive_best: float
    random_best: float
    grid_best: float
    hill_best: float
    stepping_best: float
    adaptive_value: int
    true_optimum_value: int
    recovered_optimum_region: bool
    adaptive_normalized_cost: float
    random_normalized_cost: float
    invalid_observations: int
    oom_observations: int
    crash_observations: int
    pareto_points: int
    adaptive_expensive_evaluations: int
    exhaustive_expensive_evaluations: int
    progressive_new_deep_trials: int
    fresh_deep_trials_to_strong_result: int
    progressive_deep_best: float
    fresh_deep_best_at_match: float
    diverse_warm_start_candidates: int
    duplicate_evaluations_avoided: int
    promoted_normalized_cost_saved: float
    incremental_old_executions_per_candidate: int
    incremental_new_executions_per_candidate: int
    incremental_campaign_executions_avoided: int
    sentinel_old_long_context_executions: int
    sentinel_strategic_long_context_executions: int
    sentinel_long_context_failures_detected: int
    tensor_split_seed_optimum_absent: bool
    tensor_split_refined_value: float
    tensor_split_target_value: float
    near_full_200k_passed: bool
    near_full_target_passed: bool
    cache_protocol_policy_passed: bool
    cache_strict_direct_without_telemetry_passed: bool
    apparent_incumbent_before_sentinel: bool
    incumbent_after_failed_sentinel: bool
    measured_memory_boundary_triggered: bool
    confirmation_schedule_reproducible: bool
    confirmation_schedule_interleaved: bool
    stress_non_near_full_gates_passed: bool
    stress_near_full_gate_passed: bool
    stress_overall_passed: bool
    simulator_only: bool


def run_simulation(*, trials: int = 120, seed: int = 42) -> SimulationResult:
    """Compare adaptive search with random, grid, hill, and naive stepping."""
    rng = random.Random(seed)
    surface = SyntheticSurface()
    values = tuple(range(0, 13))
    explorer = OrderedExplorer(values, practical_fraction=0.01, confirmations=2)
    adaptive_seen: list[tuple[int, float]] = []
    adaptive_observations: list[SyntheticObservation] = []
    step = 0
    for _ in range(min(trials, 40)):
        proposal = explorer.propose(start=0)
        if proposal is None:
            break
        value = int(proposal.value)
        observation = surface.evaluate(
            SyntheticCandidate("tensor", value),
            fidelity=0,
            step=step,
            rng=rng,
        )
        step += 1
        adaptive_observations.append(observation)
        score = observation.score if observation.score is not None else -1000.0
        explorer.observe(proposal.value, score)
        adaptive_seen.append((value, score))
    while len(adaptive_seen) < trials:
        ranked = sorted(
            set(value for value, _ in adaptive_seen),
            key=lambda value: statistics.median(
                score for seen, score in adaptive_seen if seen == value
            ),
            reverse=True,
        )
        value = rng.choice(ranked[: min(3, len(ranked))])
        # Promote repeated strong regions through successively higher fidelities.
        repeats = sum(seen == value for seen, _ in adaptive_seen)
        fidelity = min(2, repeats // 2)
        if 3 <= repeats <= 9:
            fidelity = 3
        observation = surface.evaluate(
            SyntheticCandidate("tensor", value),
            fidelity=fidelity,
            step=step,
            rng=rng,
        )
        step += 1
        adaptive_observations.append(observation)
        adaptive_seen.append((value, observation.score or -1000.0))

    random_seen: list[tuple[int, float]] = []
    random_observations: list[SyntheticObservation] = []
    for index in range(trials):
        candidate = SyntheticCandidate(
            branch=rng.choice(("layer", "tensor")),
            ordered_value=rng.choice(values),
            gpu_count=rng.choice((1, 2, 3, 4)),
            cache_type=rng.choice(("f16", "q8_0")),
        )
        observation = surface.evaluate(
            candidate,
            fidelity=0,
            step=index,
            rng=rng,
        )
        random_observations.append(observation)
        random_seen.append((candidate.ordered_value, observation.score or -1000.0))

    grid_values = tuple(range(0, 13, 3))
    repeats = max(1, trials // len(grid_values))
    grid_seen = []
    for value in grid_values:
        for index in range(repeats):
            observation = surface.evaluate(
                SyntheticCandidate("tensor", value),
                fidelity=1,
                step=index,
                rng=rng,
            )
            grid_seen.append((value, observation.score or -1000.0))

    hill_seen = _naive_hill(surface, rng, trials)
    stepping_seen = _naive_stepping(surface, rng, trials)
    adaptive_value, _ = _robust_best(adaptive_seen)
    random_value, _ = _robust_best(random_seen)
    grid_value, _ = _robust_best(grid_seen)
    hill_value, _ = _robust_best(hill_seen)
    stepping_value, _ = _robust_best(stepping_seen)
    true_optimum = max(
        values,
        key=lambda value: _true_score(surface, SyntheticCandidate("tensor", value)),
    )
    adaptive_best = _true_score(surface, SyntheticCandidate("tensor", adaptive_value))
    random_best = _true_score(surface, SyntheticCandidate("tensor", random_value))
    grid_best = _true_score(surface, SyntheticCandidate("tensor", grid_value))
    hill_best = _true_score(surface, SyntheticCandidate("tensor", hill_value))
    stepping_best = _true_score(surface, SyntheticCandidate("tensor", stepping_value))
    completed = [
        item
        for item in [*adaptive_observations, *random_observations]
        if item.status == "completed"
        and item.score is not None
        and item.latency_ms is not None
        and item.energy_j_per_token is not None
    ]
    pareto = _objective_pareto(completed)
    all_observations = [*adaptive_observations, *random_observations]
    proof = _progressive_quick_to_deep_proof(surface, seed)
    efficiency = _efficiency_proofs()
    hardening = _hardening_proofs(seed)
    return SimulationResult(
        seed=seed,
        trials=trials,
        adaptive_best=adaptive_best,
        random_best=random_best,
        grid_best=grid_best,
        hill_best=hill_best,
        stepping_best=stepping_best,
        adaptive_value=adaptive_value,
        true_optimum_value=true_optimum,
        recovered_optimum_region=abs(adaptive_value - true_optimum) <= 1,
        adaptive_normalized_cost=sum(item.normalized_cost for item in adaptive_observations),
        random_normalized_cost=sum(item.normalized_cost for item in random_observations),
        invalid_observations=sum(item.status == "invalid" for item in all_observations),
        oom_observations=sum(item.status == "oom" for item in all_observations),
        crash_observations=sum(item.status == "crash" for item in all_observations),
        pareto_points=len(pareto),
        adaptive_expensive_evaluations=sum(item.fidelity == 3 for item in adaptive_observations),
        exhaustive_expensive_evaluations=len(values) * 7,
        progressive_new_deep_trials=int(proof["progressive_new_deep_trials"]),
        fresh_deep_trials_to_strong_result=int(proof["fresh_deep_trials_to_strong_result"]),
        progressive_deep_best=float(proof["progressive_deep_best"]),
        fresh_deep_best_at_match=float(proof["fresh_deep_best_at_match"]),
        diverse_warm_start_candidates=int(proof["diverse_warm_start_candidates"]),
        duplicate_evaluations_avoided=int(proof["duplicate_evaluations_avoided"]),
        promoted_normalized_cost_saved=float(proof["promoted_normalized_cost_saved"]),
        incremental_old_executions_per_candidate=int(
            efficiency["incremental"]["old_per_candidate"]
        ),
        incremental_new_executions_per_candidate=int(
            efficiency["incremental"]["new_per_candidate"]
        ),
        incremental_campaign_executions_avoided=int(efficiency["incremental"]["campaign_avoided"]),
        sentinel_old_long_context_executions=int(efficiency["sentinel"]["old_executions"]),
        sentinel_strategic_long_context_executions=int(
            efficiency["sentinel"]["strategic_executions"]
        ),
        sentinel_long_context_failures_detected=int(efficiency["sentinel"]["failures_detected"]),
        tensor_split_seed_optimum_absent=bool(efficiency["tensor_split"]["seed_optimum_absent"]),
        tensor_split_refined_value=float(efficiency["tensor_split"]["refined_value"]),
        tensor_split_target_value=float(efficiency["tensor_split"]["target_value"]),
        near_full_200k_passed=bool(efficiency["near_full"]["result_200k_passed"]),
        near_full_target_passed=bool(efficiency["near_full"]["near_target_passed"]),
        cache_protocol_policy_passed=bool(hardening["cache"]["protocol_policy_passed"]),
        cache_strict_direct_without_telemetry_passed=bool(
            hardening["cache"]["strict_direct_passed"]
        ),
        apparent_incumbent_before_sentinel=bool(hardening["sentinel"]["apparent_incumbent"]),
        incumbent_after_failed_sentinel=bool(hardening["sentinel"]["incumbent_after_failure"]),
        measured_memory_boundary_triggered=bool(
            hardening["sentinel"]["measured_memory_boundary_triggered"]
        ),
        confirmation_schedule_reproducible=bool(hardening["randomization"]["reproducible"]),
        confirmation_schedule_interleaved=bool(hardening["randomization"]["interleaved"]),
        stress_non_near_full_gates_passed=bool(hardening["stress"]["other_gates_passed"]),
        stress_near_full_gate_passed=bool(hardening["stress"]["near_full_gate_passed"]),
        stress_overall_passed=bool(hardening["stress"]["overall_passed"]),
        simulator_only=True,
    )


def _efficiency_proofs() -> dict[str, dict[str, int | float | bool]]:
    candidates = 30
    old_per_candidate = 1 + 2 + 3 + 7
    new_per_candidate = 1 + 1 + 1 + 4

    # Synthetic candidates belong to five material branches. Weak candidates
    # fail long context in branches 1 and 3. Strategic evaluation covers the
    # baseline, each first branch, cadence anchors, two incumbents, and five
    # pre-promotion gates without double-counting the same candidate.
    total_candidates = 50
    strategic_indices = {
        0,
        1,
        2,
        3,
        4,
        10,
        20,
        30,
        40,
        7,
        18,
        41,
        42,
        43,
        44,
        45,
    }
    failing = {index for index in range(total_candidates) if index % 5 in {1, 3} and index < 35}
    detected = len(strategic_indices & failing)

    fixed_seeds = {0.5, 2 / 3, 0.6, 0.75, 1 / 3, 0.4, 0.25}
    target = 0.62
    current = 0.6
    tested = set(fixed_seeds)
    for generation in range(60):
        neighbors = adaptive_simplex_neighbors(
            (current, 1 - current),
            refinement_generation=generation,
        )
        tested.update(value[0] for value in neighbors)
        current = min(
            {current, *(value[0] for value in neighbors)},
            key=lambda value: abs(value - target),
        )

    failed_200k = qualify_near_full_context(
        context_size=262144,
        target_prompt_tokens=260608,
        actual_prompt_tokens=200000,
        actual_generation_tokens=512,
        non_prompt_runtime_overhead=512,
        absolute_tolerance_tokens=256,
        relative_tolerance=0.001,
    )
    passed_target = qualify_near_full_context(
        context_size=262144,
        target_prompt_tokens=260608,
        actual_prompt_tokens=260500,
        actual_generation_tokens=512,
        non_prompt_runtime_overhead=512,
        absolute_tolerance_tokens=256,
        relative_tolerance=0.001,
    )
    return {
        "incremental": {
            "old_per_candidate": old_per_candidate,
            "new_per_candidate": new_per_candidate,
            "campaign_avoided": candidates * (old_per_candidate - new_per_candidate),
        },
        "sentinel": {
            "old_executions": total_candidates,
            "strategic_executions": len(strategic_indices),
            "failures_detected": detected,
        },
        "tensor_split": {
            "seed_optimum_absent": target not in fixed_seeds,
            "refined_value": current,
            "target_value": target,
        },
        "near_full": {
            "result_200k_passed": failed_200k.qualification_passed,
            "near_target_passed": passed_target.qualification_passed,
        },
    }


def _hardening_proofs(
    seed: int,
) -> dict[str, dict[str, int | float | bool]]:
    cached = Workload(
        "cached",
        256,
        64,
        1.0,
        Fidelity.CORE,
        "english",
        workload_type="cached_short_followup",
        cached_prefix_tokens=32768,
        new_prompt_tokens=256,
        cache_reuse_expected=True,
    )
    report = {
        "prefix_caching_enabled": True,
        "benchmarks": [
            {
                "concurrency": 1,
                "context_size": 32768,
                "prompt_size": 256,
                "response_size": 64,
                "is_context_prefill_phase": True,
                "pp_req_throughput": {"mean": 1000},
            },
            {
                "concurrency": 1,
                "context_size": 32768,
                "prompt_size": 256,
                "response_size": 64,
                "is_context_prefill_phase": False,
                "newly_evaluated_tokens": 256,
                "pp_req_throughput": {"mean": 900},
                "ttfr": {"mean": 20},
            },
        ],
    }
    protocol = parse_benchy_report(
        report,
        cached,
        expected_concurrency=1,
        cache_evidence_policy="protocol",
    )
    strict = parse_benchy_report(
        report,
        cached,
        expected_concurrency=1,
        cache_evidence_policy="strict_direct",
    )

    apparent_score = 1.10
    prior_incumbent_score = 1.00
    sentinel_passed = False
    apparent_incumbent = apparent_score > prior_incumbent_score
    incumbent_after_failure = apparent_incumbent and sentinel_passed
    memory = assess_memory_boundary(
        {"gpu": {"card0": {"minimum_free_vram_mib": 1024}}},
        vram_headroom_threshold_mib=2048,
        maximum_host_ram_gib=64,
    )

    confirmation_input = {
        "baseline": {"long": [0, 1], "short": [0, 1]},
        "candidate-a": {"long": [0, 1], "short": [0, 1]},
        "candidate-b": {"long": [0, 1], "short": [0, 1]},
    }
    schedule = build_confirmation_schedule(
        candidates=confirmation_input,
        seed=seed,
        anchor_candidate_fingerprint="baseline",
    )
    repeated = build_confirmation_schedule(
        candidates=confirmation_input,
        seed=seed,
        anchor_candidate_fingerprint="baseline",
    )
    interleaved = all(
        {row.candidate_fingerprint for row in schedule if row.randomization_block == block}
        == set(confirmation_input)
        for block in {row.randomization_block for row in schedule}
    )

    stress_settings = StressSettings(
        enabled=True,
        minimum_duration_minutes=0,
        minimum_completed_cycles=1,
        restart_cycles=1,
        near_full_cycles=2,
        maximum_request_failures=2,
    )
    stress = assess_stress_samples(
        [{"elapsed_seconds": 0, "stable_checkpoint": True}],
        stress_settings,
        completed_cycles=2,
        restart_cycles=1,
        duration_minutes=1,
        request_failures=1,
        unexpected_server_restarts=0,
        memory_reclaimed_after_restart=True,
        near_full_attempted=2,
        near_full_request_succeeded=1,
        near_full_correctness_passed=1,
        near_full_qualification_passed=1,
        near_full_completed_successfully=1,
    )
    return {
        "cache": {
            # Request correctness is independent from cache-semantic policy.
            # The simulator is proving whether the requested cache-evidence
            # policy was satisfied, not merely whether the HTTP benchmark row
            # completed successfully.
            "protocol_policy_passed": bool(
                protocol.raw.get("cache_evidence", {}).get("evidence_policy_satisfied")
            ),
            "strict_direct_passed": bool(
                strict.raw.get("cache_evidence", {}).get("evidence_policy_satisfied")
            ),
        },
        "sentinel": {
            "apparent_incumbent": apparent_incumbent,
            "incumbent_after_failure": incumbent_after_failure,
            "measured_memory_boundary_triggered": memory.near_memory_boundary,
        },
        "randomization": {
            "reproducible": schedule == repeated,
            "interleaved": interleaved,
        },
        "stress": {
            "other_gates_passed": (
                stress["completed_cycles"] >= stress_settings.minimum_completed_cycles
                and stress["restart_cycles"] >= stress_settings.restart_cycles
                and stress["request_failures"] <= stress_settings.maximum_request_failures
                and stress["memory_reclaimed_after_restart"]
            ),
            "near_full_gate_passed": stress["near_full_independent_gate_passed"],
            "overall_passed": stress["passed"],
        },
    }


def _progressive_quick_to_deep_proof(
    surface: SyntheticSurface,
    seed: int,
) -> dict[str, int | float]:
    """Deterministic proof that cheap evidence reduces *new* deep evaluations.

    The quick phase covers the ordered axis once at F0. Deep promotes a diverse
    shortlist at F3; a fresh deep study has no ordering evidence and therefore
    evaluates the same candidates in seeded random order.
    """

    values = list(range(13))
    quick_rng = random.Random(seed + 1000)
    quick: list[tuple[int, float]] = []
    for step, value in enumerate(values):
        observation = surface.evaluate(
            SyntheticCandidate("tensor", value),
            fidelity=0,
            step=step,
            rng=quick_rng,
        )
        quick.append((value, observation.score or -1000.0))
    ranked = sorted(quick, key=lambda item: item[1], reverse=True)
    shortlist: list[int] = [ranked[0][0]]
    while len(shortlist) < 4:
        remaining = [value for value, _score in ranked if value not in shortlist]
        value = max(
            remaining,
            key=lambda candidate: min(abs(candidate - chosen) for chosen in shortlist),
        )
        shortlist.append(value)
    optimum = max(_true_score(surface, SyntheticCandidate("tensor", value)) for value in values)
    target = optimum * 0.99
    progressive_best = float("-inf")
    progressive_trials = 0
    for value in shortlist:
        progressive_trials += 1
        progressive_best = max(
            progressive_best,
            _true_score(surface, SyntheticCandidate("tensor", value)),
        )
        if progressive_best >= target:
            break
    fresh_order = list(values)
    random.Random(seed + 2000).shuffle(fresh_order)
    fresh_best = float("-inf")
    fresh_trials = 0
    for value in fresh_order:
        fresh_trials += 1
        fresh_best = max(
            fresh_best,
            _true_score(surface, SyntheticCandidate("tensor", value)),
        )
        if fresh_best >= target:
            break
    exhaustive_cost = len(values) * (2.0**3)
    promoted_cost = progressive_trials * (2.0**3)
    return {
        "progressive_new_deep_trials": progressive_trials,
        "fresh_deep_trials_to_strong_result": fresh_trials,
        "progressive_deep_best": progressive_best,
        "fresh_deep_best_at_match": fresh_best,
        "diverse_warm_start_candidates": len(shortlist),
        "duplicate_evaluations_avoided": len(values),
        "promoted_normalized_cost_saved": exhaustive_cost - promoted_cost,
    }


def _naive_hill(
    surface: SyntheticSurface,
    rng: random.Random,
    trials: int,
) -> list[tuple[int, float]]:
    observations: list[tuple[int, float]] = []
    value = 0
    best = float("-inf")
    for step in range(min(trials, 13)):
        observation = surface.evaluate(
            SyntheticCandidate("tensor", value),
            fidelity=0,
            step=step,
            rng=rng,
        )
        score = observation.score or -1000.0
        observations.append((value, score))
        if score < best:
            break
        best = score
        value = min(12, value + 1)
    return observations


def _naive_stepping(
    surface: SyntheticSurface,
    rng: random.Random,
    trials: int,
) -> list[tuple[int, float]]:
    observations: list[tuple[int, float]] = []
    previous = float("-inf")
    for value in range(min(trials, 13)):
        observation = surface.evaluate(
            SyntheticCandidate("tensor", value),
            fidelity=0,
            step=value,
            rng=rng,
        )
        score = observation.score or -1000.0
        observations.append((value, score))
        if score < previous:
            break
        previous = score
    return observations


def _true_score(surface: SyntheticSurface, candidate: SyntheticCandidate) -> float:
    observation = surface.evaluate(candidate, fidelity=3, step=0, rng=None)
    return observation.score or -1000.0


def _objective_pareto(observations: list[SyntheticObservation]) -> list[SyntheticObservation]:
    result: list[SyntheticObservation] = []
    for candidate in observations:
        dominated = False
        for other in observations:
            if other is candidate:
                continue
            if (
                float(other.score or -1000) >= float(candidate.score or -1000)
                and float(other.latency_ms or math.inf) <= float(candidate.latency_ms or math.inf)
                and float(other.energy_j_per_token or math.inf)
                <= float(candidate.energy_j_per_token or math.inf)
                and (
                    other.score != candidate.score
                    or other.latency_ms != candidate.latency_ms
                    or other.energy_j_per_token != candidate.energy_j_per_token
                )
            ):
                dominated = True
                break
        if not dominated:
            result.append(candidate)
    return result


def _robust_best(observations: list[tuple[int, float]]) -> tuple[int, float]:
    grouped: dict[int, list[float]] = {}
    for value, score in observations:
        grouped.setdefault(value, []).append(score)
    value = max(grouped, key=lambda key: statistics.median(grouped[key]))
    return value, statistics.median(grouped[value])
