# llama-autotune 0.2.2.post46

POST46 is a search-policy release. It introduces a redesigned **adaptive coarse-to-fine** optimizer whose goal matches the project charter: given a model, a llama.cpp build, a hardware topology, a context limit and an allowed resource budget, find the *fastest stable* configuration while excluding bad regions as aggressively as possible and spending the minimum practical amount of benchmark compute.

## Why this release exists

POST45's optimizer is a breadth-first racing scheduler. It is safe and evidence-rich, but it spends confirmation compute uniformly and explores ordered knobs (batch size, micro-batch, threads, MTP counts) through static queues rather than by discovering a direction, bracketing the optimum, and refining inside the bracket. On a large domain that wastes budget on values far from the optimum and on repetitions that the measured noise does not justify.

POST46 separates the **execution/evidence engine** from the **search policy** and replaces the static ordered search with an adaptive, noise-aware one.

## Added

- **`optimizer/adaptive/` — a pure search-policy package.** Every component is deterministic under a fixed evidence stream, serializable, and testable without Docker, GPUs, or a live `llama-server`:
  - `domains` — capability-derived value domains (no hardcoded hardware grids), with linear/log2 coordinate geometry and quantum-aligned snapping.
  - `coordinate` — one-dimensional search with explicit convergence states: `UNEXPLORED → DIRECTION_PROBING → EXPANDING → BRACKETED → REFINING → CONFIRMING → CONVERGED`, plus `BLOCKED` and `DOMINATED`.
  - `noise` — a learned relative-noise model and a confirmation policy that turns measured gaps into `clear win / marginal / tie / clear loss` decisions.
  - `branches` — structural (categorical) branch incumbents with noise-aware domination and **Pareto-specialist preservation** (a branch that leads on any objective is never pruned).
  - `policy` — the orchestrator that seeds branches, prunes dominated ones, and runs coordinate descent inside the leading branch.
- **`optimizer.method = "adaptive"`** selects the new backend through a `RacingOptimizer`-shaped facade, so the existing runner lifecycle (`propose`/`observe`, budget admission, checkpointing) drives it unchanged.
- **OOM-boundary learning.** For resource-monotone parameters an out-of-memory result shrinks the domain's upper bound on the quantum grid instead of re-testing infeasible values.
- **Synthetic-surface test suite** (`tests/test_adaptive_policy.py`) covering unimodal, boundary-optimum, plateau, noisy, structural-branch/Pareto, OOM-boundary, resume round-trip, and efficiency-versus-naive-grid scenarios.

## Changed

- Confirmation compute is now driven by measured noise rather than fixed repetition counts: a large, clearly-real improvement is accepted with minimal repeats; a marginal one earns a confirmation run; an effectively tied candidate is treated as equivalent.
- The test suite is now runnable on Windows (portable file locking via `fcntl`/`msvcrt`, portable fixture paths, guarded `fsync`, and closed sqlite connections) with no change to POSIX behavior.

## Compatibility

- `optimizer.method` now accepts `"racing"` (default, unchanged) or `"adaptive"`. Existing configurations omit the field and continue to use `racing`, so current studies are unaffected.
- The adaptive backend is opt-in and additive; no existing storage schema, evidence format, or `racing` behavior is altered.

## Known scope

The adaptive backend is a search-policy-first integration. Racing-only scheduler features (breadth frontier draining, promotion generations, protected comparison frontier) are satisfied with safe minimal semantics under `adaptive`; the `racing` method remains the authoritative full-lifecycle backend. Migrating an existing POST45 study to the adaptive evidence model is intentionally not performed automatically.
