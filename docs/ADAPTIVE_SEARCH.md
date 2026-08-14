# Adaptive Coarse-to-Fine Search Policy (POST46)

This document describes the redesigned search policy introduced in
`0.2.2.post46`, implemented in `src/llama_autotune/optimizer/adaptive/`.

## Goal

Given a model, a llama.cpp build, a hardware topology, a context limit and an
allowed resource budget, **automatically find the fastest stable llama.cpp
configuration**, while excluding bad regions as aggressively as possible and
spending the minimum practical amount of benchmark compute.

## Architectural principle: separate policy from execution

POST45's `RacingOptimizer` mixes three concerns: (1) *what to try next* (search
policy), (2) *how to run it and record evidence* (execution/evidence engine),
and (3) *how to order and promote work* (scheduler). POST46 extracts concern (1)
into a pure package with no dependency on Docker, the database, or the scheduler:

```
optimizer/adaptive/
├── domains.py    ParameterDomain / DomainRegistry  (capability-derived value sets)
├── coordinate.py CoordinateSearch                  (1-D line search state machine)
├── noise.py      NoiseModel / ConfirmationPolicy   (learned noise → confirmation)
├── branches.py   BranchManager / BranchState       (structural branches, Pareto)
├── policy.py     AdaptiveSearchPolicy              (orchestrator over param dicts)
├── adapter.py    AdaptiveProposalAdapter           (Candidate/TrialOutcome bridge)
└── facade.py     AdaptiveOptimizer                 (RacingOptimizer-shaped backend)
```

Every component is deterministic under a fixed evidence stream and fully
serializable (`state_dict` / `from_state_dict`), so the whole policy can be driven
by a synthetic objective surface in tests.

## Parameter domains (no hardcoded grids)

A `ParameterDomain` is the legal, capability-derived value set for one parameter.
Ordered domains carry numeric bounds, a quantum and a scale (`linear` or `log2`);
structural domains carry a finite value set. Coordinate geometry (steps,
midpoints) happens in the domain's scale, but **quantum snapping always happens in
value space** so hardware-aligned grids survive both scales. Domains are supplied
by `build_domain_registry(search_space)` from the existing `SearchSpace`, never
hardcoded.

## One-dimensional search: direction → expand → bracket → refine

`CoordinateSearch` replaces static breadth queues for ordered knobs:

1. **Direction probing** — probe one step either side of the incumbent to find
   which direction improves.
2. **Expansion** — keep stepping in the improving direction until the improvement
   stops or the boundary is reached.
3. **Bracketing** — the incumbent's two non-improving neighbors bracket the
   optimum.
4. **Refinement** — bisect the bracket (in coordinate space, snapped to the
   quantum grid) until no untested midpoint remains at domain resolution.
5. **Confirmation** — re-measure the incumbent only as much as the learned noise
   requires, then mark `CONVERGED`.

Explicit states are persisted: `UNEXPLORED, DIRECTION_PROBING, EXPANDING,
BRACKETED, REFINING, CONFIRMING, CONVERGED, BLOCKED, DOMINATED`. The search never
enumerates the domain — every proposal is a directional probe, an expansion step,
or a bracket bisection.

### OOM-boundary learning

For `resource_monotone` parameters (larger ⇒ more memory), an out-of-memory
result shrinks the domain's upper bound to one quantum below the failed value on
the value-space grid. The incumbent is re-derived from the surviving observations,
and the search continues below the learned boundary instead of re-testing
infeasible values.

## Noise-aware confirmation

POST45 repeated every candidate a fixed number of times. `NoiseModel` instead
learns the actual relative run-to-run variability from evidence (median of
relative deviations, floored so a silent synthetic surface still leaves a sensible
margin). `ConfirmationPolicy` turns a measured gap plus that noise into a decision:

- gap ≫ margin → **clear win / clear loss** (accept/reject, no extra repeats)
- gap ≈ margin → **marginal** (earn a confirmation run)
- gap ≪ practical floor → **tie** (treat as equivalent)

`practical_fraction` is the smallest relative improvement worth chasing, guarding
against over-tuning insignificant differences.

## Structural branches and Pareto preservation

Categorical parameters (`split_mode`, cache types, flash attention) define
qualitatively different execution regimes and do not line-search well. Each
structural configuration is a **branch** with its own incumbent. `BranchManager`
compares branches noise-aware:

- a branch that is *clearly* worse than another is marked `DOMINATED` and stops
  receiving budget;
- a branch that leads on *any* tracked objective (e.g. prompt throughput) is a
  **Pareto specialist** and is preserved even when it loses the scalar score.

## Orchestrator

`AdaptiveSearchPolicy` composes the pieces:

1. Seed every structural branch once with default ordered values.
2. Prune dominated branches.
3. Run coordinate descent inside the leading branch (cycling over ordered
   parameters, adopting improving values into the incumbent).
4. When no coordinate can move, re-prune and either switch to the next active
   branch or declare convergence.

## Integration

`AdaptiveProposalAdapter` translates parameter dictionaries to `Candidate` objects
and `TrialOutcome`s back into policy evidence (score, per-objective metrics, and
OOM/infeasible failure mapping). `AdaptiveOptimizer` is a `RacingOptimizer`-shaped
facade so the runner's existing `propose`/`observe` lifecycle drives the adaptive
policy. It is selected with `optimizer.method = "adaptive"`; `racing` remains the
default and is untouched.

## Testing

`tests/test_adaptive_policy.py` drives the policy with deterministic synthetic
surfaces — no Docker, GPU, or live server required. Scenarios cover unimodal
optima, boundary optima, plateaus, noisy surfaces, structural branches with Pareto
preservation, OOM boundaries, resume round-trips, and efficiency versus a naive
grid enumeration.
