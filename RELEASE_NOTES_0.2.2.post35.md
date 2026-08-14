# llama-autotune 0.2.2.post35

POST35 fixes the live POST34 QUICK resume scheduler starvation that produced 6,452 budget-defer observations without creating a new SQLite trial.

## Root cause

The StudyRunner and RacingOptimizer deliberately use two different fingerprints:

- the StudyRunner execution/database fingerprint describes the normalized effective server configuration plus immutable/container/model context;
- the RacingOptimizer proposal fingerprint describes the optimizer candidate parameters and fidelity.

POST34 accidentally inserted the StudyRunner execution fingerprint into `excluded_fingerprints`, while `propose()` and `propose_frontier()` compare exclusions against the optimizer proposal fingerprint. The exclusion therefore never matched, so the same unaffordable F1 could be deferred and immediately selected again forever.

## Changes

- Added `RacingOptimizer.proposal_fingerprint()` as the explicit public identity for proposal/exclusion bookkeeping.
- Added `StudyRunner._scheduler_exclusion_fingerprint()` to make the fingerprint namespace boundary explicit.
- Budget-blocked scheduler work now adds the optimizer proposal fingerprint to the exclusion set, while retaining the execution/database fingerprint separately for diagnostics.
- `budget-deferred-work.json` now records both `candidate_fingerprint` (execution identity) and `proposal_fingerprint` (optimizer identity).
- Added regressions for the exact live frontier shape `F1, F1, F2, F0-layer, F0-row`, with priority ordering frozen so the test cannot pass accidentally because synthetic evidence produces a different order.
- Added a regression proving that the former execution fingerprint does not exclude an optimizer proposal and documents the POST34 busy-loop failure mode.

## Acceptance target

With QUICK phase remaining normalized cost approximately `9.458333`, F1 work costing approximately `10.416667` must be deferred at most once per distinct proposal during a phase invocation. The scheduler must then skip ineligible/higher-fidelity work and admit an affordable F0 `branch_seed` (`split_mode=layer` or `split_mode=row`) into SQLite and begin execution.
