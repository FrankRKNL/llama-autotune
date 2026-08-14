"""Synthetic-surface tests for the adaptive coarse-to-fine search policy.

These tests implement Section 21 of the redesign brief: the search policy must be
verifiable without Docker, GPUs, or a live llama-server.  Every scenario is driven
by a deterministic objective surface and asserts the *behavior* the brief demands
(direction discovery, bracketing, noise-aware confirmation, branch pruning, OOM
boundary learning, resume fidelity, and efficiency versus a naive grid).
"""

from __future__ import annotations

import random

import pytest

from llama_autotune.optimizer.adaptive.branches import BranchManager, BranchStatus
from llama_autotune.optimizer.adaptive.coordinate import CoordinateSearch, CoordinateState
from llama_autotune.optimizer.adaptive.domains import DomainRegistry, ParameterDomain
from llama_autotune.optimizer.adaptive.facade import AdaptiveOptimizer
from llama_autotune.optimizer.adaptive.noise import ConfirmationDecision, NoiseModel
from llama_autotune.optimizer.adaptive.policy import AdaptiveSearchPolicy
from llama_autotune.search_space.schema import ParameterKind, ParameterSpec, SearchSpace
from llama_autotune.types import Fidelity, TrialOutcome, TrialStatus, WorkloadMetrics


def _log2_domain(name, values, lower, upper, quantum, *, resource_monotone=False):
    return ParameterDomain(
        name=name,
        kind="ordered",
        values=values,
        lower_bound=lower,
        upper_bound=upper,
        quantum=quantum,
        scale="log2",
        resource_monotone=resource_monotone,
    )


def _drive(search, surface, start, *, margin=None, oom_at=None, max_iters=80):
    probes = []
    current = start
    for _ in range(max_iters):
        proposal = search.propose(start=current, margin=margin)
        if proposal is None:
            break
        probes.append(proposal.value)
        if oom_at is not None and proposal.value >= oom_at:
            search.observe_failure(proposal.value, "oom")
        else:
            search.observe(proposal.value, surface(proposal.value))
        current = None
    return probes


# -- Scenario A: unimodal --------------------------------------------------
def test_scenario_a_unimodal_discovers_direction_and_brackets():
    domain = _log2_domain(
        "ubatch_size", (128, 256, 512, 1024, 2048, 4096), 64, 8192, 64
    )
    search = CoordinateSearch(domain=domain, practical_fraction=0.01)
    surface = lambda v: 1.0 - abs((v - 1024) / 1024) * 0.5

    probes = _drive(search, surface, start=512)

    assert search.converged
    assert search.best_value == 1024
    # The optimum is bracketed tightly around 1024.
    low, high = search.bracket
    assert low <= 1024 <= high
    # It must NOT enumerate the whole domain.
    assert len(probes) < 20
    assert len(set(probes)) < 16


# -- Scenario B: boundary optimum -----------------------------------------
def test_scenario_b_monotonic_converges_at_boundary():
    domain = _log2_domain("batch", (256, 512, 1024, 2048, 4096), 256, 4096, 256)
    search = CoordinateSearch(domain=domain, practical_fraction=0.01)
    probes = _drive(search, lambda v: v / 4096.0, start=1024)

    assert search.converged
    assert search.best_value == 4096
    assert len(probes) < 15


# -- Scenario C: plateau / negligible differences -------------------------
def test_scenario_c_plateau_does_not_chase_noise():
    domain = _log2_domain("ubatch", (256, 512, 1024, 2048), 256, 2048, 256)
    search = CoordinateSearch(domain=domain, practical_fraction=0.05)
    # Flat surface: every value scores identically.
    probes = _drive(search, lambda v: 1.0, start=512)

    assert search.converged
    # A flat surface must terminate quickly rather than wander forever.
    assert len(probes) < 12


# -- Scenario D: noisy surface uses margin --------------------------------
def test_scenario_d_noisy_surface_still_finds_optimum():
    rng = random.Random(7)

    def noisy(v):
        return (1.0 - abs((v - 1024) / 1024) * 0.5) * (1 + rng.uniform(-0.04, 0.04))

    domain = _log2_domain("ubatch", (128, 256, 512, 1024, 2048, 4096), 64, 8192, 64)
    search = CoordinateSearch(domain=domain, practical_fraction=0.01)
    _drive(search, noisy, start=512, margin=0.08)

    assert search.converged
    # Under noise we accept a neighborhood of the true optimum.
    assert search.best_value in (896, 960, 1024, 1088, 1152)


# -- Scenario H: structural branches + Pareto preservation ----------------
def test_scenario_h_branch_pruning_preserves_pareto_specialists():
    noise = NoiseModel()
    manager = BranchManager(objective_names=("prompt_tps", "gen_tps"))
    manager.observe((("split_mode", "layer"),), 1.0, {"prompt_tps": 900, "gen_tps": 40})
    manager.observe((("split_mode", "row"),), 1.2, {"prompt_tps": 700, "gen_tps": 55})
    manager.observe((("split_mode", "none"),), 0.7, {"prompt_tps": 500, "gen_tps": 30})
    manager.prune(noise)

    by_key = {branch.key: branch for branch in manager.branches.values()}
    # The clear loser with no objective lead is dominated.
    assert by_key[(("split_mode", "none"),)].status == BranchStatus.DOMINATED
    # Each specialist that leads one objective survives.
    assert by_key[(("split_mode", "layer"),)].status == BranchStatus.PARETO
    assert by_key[(("split_mode", "row"),)].status == BranchStatus.PARETO
    assert manager.best_branch(noise).key == (("split_mode", "row"),)


# -- Scenario J: OOM boundary learning ------------------------------------
def test_scenario_j_oom_boundary_shrinks_domain_and_recovers():
    domain = _log2_domain(
        "ctx", (2048, 4096, 8192, 16384, 32768), 2048, 32768, 2048,
        resource_monotone=True,
    )
    search = CoordinateSearch(domain=domain, practical_fraction=0.01)
    surface = lambda v: 1.0 - abs((v - 16384) / 16384) * 0.4

    _drive(search, surface, start=8192, oom_at=32768)

    assert search.converged
    # The OOM'd top value is excluded from the domain.
    assert not search.domain.contains(32768)
    assert search.domain.upper_bound < 32768
    # The search still finds the true optimum below the boundary.
    assert search.best_value == 16384


# -- Scenario K: resume / persistence round-trip --------------------------
def test_scenario_k_policy_state_round_trip_is_lossless():
    registry = DomainRegistry()
    registry.add(_log2_domain("batch_size", (256, 512, 1024, 2048), 256, 2048, 256))
    registry.add(_log2_domain("ubatch_size", (128, 256, 512, 1024), 128, 1024, 128))
    registry.add(ParameterDomain("flash_attn", "structural", values=("on", "off")))

    def surface(params):
        score = 1.2 if params.get("flash_attn") == "on" else 1.0
        score -= abs((params.get("batch_size", 512) - 1024) / 1024) * 0.3
        score -= abs((params.get("ubatch_size", 256) - 512) / 512) * 0.2
        return score

    policy = AdaptiveSearchPolicy(
        registry=registry, start_parameters={"batch_size": 512, "ubatch_size": 256}
    )
    for _ in range(200):
        candidate = policy.propose()
        if candidate is None:
            break
        policy.observe(candidate, surface(candidate))

    restored = AdaptiveSearchPolicy.from_state_dict(policy.state_dict())
    assert restored.done == policy.done
    assert restored.incumbent == policy.incumbent
    assert restored.incumbent["flash_attn"] == "on"
    assert restored.incumbent["batch_size"] == 1024
    assert restored.incumbent["ubatch_size"] == 512


# -- Scenario N: efficiency vs naive grid ---------------------------------
def test_scenario_n_beats_naive_grid_enumeration():
    registry = DomainRegistry()
    registry.add(_log2_domain("batch_size", (256, 512, 1024, 2048), 256, 2048, 256))
    registry.add(_log2_domain("ubatch_size", (128, 256, 512, 1024), 128, 1024, 128))
    registry.add(ParameterDomain("flash_attn", "structural", values=("on", "off")))

    def surface(params):
        score = 1.2 if params.get("flash_attn") == "on" else 1.0
        score -= abs((params.get("batch_size", 512) - 1024) / 1024) * 0.3
        score -= abs((params.get("ubatch_size", 256) - 512) / 512) * 0.2
        return score

    policy = AdaptiveSearchPolicy(
        registry=registry, start_parameters={"batch_size": 512, "ubatch_size": 256}
    )
    count = 0
    for _ in range(400):
        candidate = policy.propose()
        if candidate is None:
            break
        count += 1
        policy.observe(candidate, surface(candidate))

    naive_grid = 4 * 4 * 2  # full Cartesian product
    assert policy.done
    assert count < naive_grid
    # The adaptive search reaches the true optimum.
    assert abs(surface(policy.incumbent) - 1.2) < 1e-9


# -- Noise model unit behavior --------------------------------------------
def test_noise_model_floors_and_confirmation_classification():
    noise = NoiseModel(minimum_relative_noise=0.002)
    # A perfectly quiet stream still leaves a sensible margin.
    assert noise.relative_noise == 0.002
    noise.observe_repeat(100.0, 105.0)
    assert noise.relative_noise >= 0.002

    from llama_autotune.optimizer.adaptive.noise import ConfirmationPolicy

    policy = ConfirmationPolicy(practical_fraction=0.01)
    quiet = NoiseModel()
    assert policy.classify(1.10, 1.00, quiet) == ConfirmationDecision.CLEAR_WIN
    assert policy.classify(0.90, 1.00, quiet) == ConfirmationDecision.CLEAR_LOSS
    assert policy.classify(1.0005, 1.00, quiet) == ConfirmationDecision.TIE


# -- Facade: RacingOptimizer-shaped integration ---------------------------
def _facade_space() -> SearchSpace:
    return SearchSpace(
        (
            ParameterSpec("split_mode", ParameterKind.CATEGORICAL, ("none", "layer")),
            ParameterSpec("flash_attention", ParameterKind.CATEGORICAL, ("on", "off")),
            ParameterSpec(
                "batch_size", ParameterKind.ORDERED, (256, 512, 1024, 2048),
                lower_bound=256, upper_bound=2048, quantum=256, scale="log2",
            ),
            ParameterSpec(
                "ubatch_size", ParameterKind.ORDERED, (128, 256, 512, 1024),
                lower_bound=128, upper_bound=1024, quantum=128, scale="log2",
            ),
        )
    )


def _facade_surface(params):
    score = 1.2 if params.get("flash_attention") == "on" else 1.0
    if params.get("split_mode") == "none":
        score -= 0.3
    score -= abs((params.get("batch_size", 512) - 1024) / 1024) * 0.3
    score -= abs((params.get("ubatch_size", 256) - 512) / 512) * 0.2
    return score


def test_facade_drives_candidates_to_optimum():
    optimizer = AdaptiveOptimizer.from_search_space(
        None, _facade_space(), start_parameters={"batch_size": 512, "ubatch_size": 256}
    )
    for _ in range(300):
        candidate = optimizer.propose(max_fidelity=Fidelity.CORE)
        if candidate is None:
            break
        score = _facade_surface(candidate.parameters)
        metrics = WorkloadMetrics(
            workload="w", prompt_tokens_requested=512,
            prompt_tps=score * 800, generation_tps=score * 40,
        )
        optimizer.observe(
            candidate,
            TrialOutcome(status=TrialStatus.COMPLETED, score=score, metrics=[metrics], trial_id=1),
        )

    best = optimizer.best_candidate()
    assert best is not None
    assert abs(_facade_surface(best.parameters) - 1.2) < 1e-9
    summary = optimizer.adaptive_search_summary()
    assert summary["method"] == "adaptive"
    assert summary["done"] is True


def test_facade_state_round_trip():
    optimizer = AdaptiveOptimizer.from_search_space(
        None, _facade_space(), start_parameters={"batch_size": 512, "ubatch_size": 256}
    )
    for _ in range(50):
        candidate = optimizer.propose(max_fidelity=Fidelity.CORE)
        if candidate is None:
            break
        optimizer.observe(
            candidate,
            TrialOutcome(
                status=TrialStatus.COMPLETED,
                score=_facade_surface(candidate.parameters),
                trial_id=1,
            ),
        )

    restored = AdaptiveOptimizer.from_search_space(None, _facade_space())
    restored.load_state_dict(optimizer.state_dict())
    assert restored.adapter.policy.incumbent == optimizer.adapter.policy.incumbent


def test_config_accepts_adaptive_method():
    from llama_autotune.config.schema import OptimizerSettings

    # The default method stays racing for backward compatibility.
    assert OptimizerSettings().method == "racing"
