# llama-autotune 0.2.2.post27

post27 is a focused normalized-cost hard-cap release discovered during the first real
post26 smoke run. The post26 scoring, fidelity isolation, adaptive-evidence and
convergence fixes remain intact.

## Confirmed live bug

A phase with `normalized_cost_budget = 5` admitted a fidelity-0 baseline whose base
cost was `1.0`, then ran the mandatory 65,536+256-token baseline long-context sentinel.
The final phase cost became `11.708333` F0 units and the phase stopped only after the
budget had already been exceeded. Accounting was correct; admission control was not.

For the observed workload set, the arithmetic is exact:

- F0 workload token work: `(1024+512) + (4096+512) = 6144`
- sentinel token work: `65536 + 256 = 65792`
- sentinel cost: `65792 / 6144 = 10.708333...`
- admitted trial + sentinel: `1 + 10.708333... = 11.708333...`

## post27 behavior

- A new trial is admitted only when its full base normalized cost fits both the phase
  and study remaining budgets.
- A known pre-score sentinel is included in admission cost. Mandatory baseline and
  pre-promotion sentinels therefore cannot push a new trial beyond either hard cap.
- Optional pre-score sentinels are dropped before rejecting an otherwise affordable
  candidate; minimum evidence reservation remains protected.
- Conditional post-score sentinels (for example a newly apparent incumbent or a
  measured memory boundary) are checked immediately before execution. If the extra
  sentinel does not fit, it is persisted as `deferred-budget` and is not executed.
- A trial with `incumbent_pending_sentinel=true` cannot be promoted as if validation
  had completed. Its measured performance evidence remains available for search.
- A sentinel already scheduled before a clean interruption remains admitted on resume;
  post27 does not strand previously committed atomic work.
- Study status now exposes a `sentinels.deferred_budget` count.

## Compatibility

The score protocol, comparison-evidence protocol, normalized-cost accounting protocol,
and adaptive-evidence protocol are unchanged from post26. Existing post26 studies can
be opened by post27. Historical over-budget cost remains historical evidence; the new
hard admission cap applies to new work.

The first post26 smoke study may therefore be retained rather than re-benchmarked. Its
completed baseline and sentinel evidence are valid; post27 can continue into a later
phase after normal preflight checks.

## Regression coverage

post27 adds tests for:

- the exact live `5 -> 11.708333` case;
- the exact admission boundary (`11.7083` rejected, `11.7084` accepted);
- phase and study hard caps independently;
- optional sentinel suppression before candidate rejection;
- conditional post-score sentinel deferral;
- promotion blocking while post-score sentinel validation is pending;
- already-admitted sentinel reservation across resume.
