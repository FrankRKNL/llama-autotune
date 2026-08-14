# llama-autotune 0.2.2.post29

## Work-conserving normalized-cost admission

post29 fixes a live acceptance defect observed in QUICK after post28 fixed-GPU validation.
A phase with 9.45833 normalized-cost units remaining stopped because the queue head was
an F1 candidate requiring 10.4167 units, even though F0 layer/row branch seeds and
adaptive refinements costing about 1.0 unit were still pending.

The scheduler now:

- defers an unaffordable candidate instead of terminating the phase;
- preserves that candidate on the optimizer frontier for a later phase/invocation;
- excludes the deferred fingerprint for the rest of the current phase invocation so
  cheaper work can pass it;
- rotates unaffordable proposed-but-not-started pending trials rather than allowing
  them to monopolize the phase;
- terminates only when proposal space is exhausted or no new base trial can fit the
  remaining phase/study hard cap;
- persists `budget-deferred-work.json` with the admission evidence and remaining cost;
- retains post27 hard-cap semantics: work is never started if its required base plus
  known mandatory pre-score sentinel cost does not fit.

## Phase-budget planning diagnostics

`doctor --config` now reports `phase_budget_planning`. For each enabled phase it shows:

- maximum fidelity;
- normalized cost of one full-fidelity candidate;
- configured phase budget;
- configured minimum informative trials;
- maximum count of full-fidelity candidates that could fit if no reuse reduced cost;
- whether full-fidelity-only completion can satisfy that minimum.

This is advisory, not a validation failure. Multi-fidelity phases are allowed to rely
on cheaper evidence plus selective promotion.

## Compatibility

No score, comparison-evidence, normalized-cost, adaptive-evidence, or fixed-GPU
protocol identifier changes. Existing post28 study evidence remains compatible.
A completed phase may be explicitly invoked again under post29; its consumed phase
cost remains in the database, so only the remaining budget is available.

## Validation

- 335 tests collected.
- 334 sandbox-runnable tests pass.
- The sole sandbox failure is the intentional real `llama-benchy` capability test,
  because the sandbox has no `llama-benchy` executable. The target llm-lab provides
  llama-benchy 0.4.0 and should run all 335 tests.
