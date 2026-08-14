# llama-autotune 0.2.2.post39

POST39 is a narrowly scoped recovery-budget and reuse-aware admission release for the live STANDARD study damaged by the POST37 F2 baseline-ordering bug.

## Fixed

- Budget admission now reserves only *missing compatible atomic workload executions* for normal candidates instead of always reserving the full fidelity cost. Existing lower-fidelity repetitions and salvaged raw executions therefore reduce admission cost exactly as the execution planner will reduce actual work.
- Added a durable `recovery_budget_allowances` ledger that expands only a documented phase admission ceiling and leaves the immutable study configuration and study-level hard budget untouched.
- Recovery allowances are candidate/fidelity scoped: unrelated F0/F1/F2 work cannot consume software-recovery room.
- Added automatic read-only calculation of the minimum MissingBaselineEvidence recovery allowance from the committed source-trial executions and the exact incremental canonical-baseline work still missing.
- The calculated allowance may never exceed compute attributable to the source software failure.
- Recovery scheduler priority is explicit: first the missing same-fidelity canonical baseline, then the salvaged source candidate so its committed executions can be scored, then normal frontier work.
- Recovered candidates with complete compatible raw executions can be admitted with zero benchmark execution cost; the server may still perform normal correctness/content/qualification checks.
- `watch` reports configured phase budget separately from the auditable recovery allowance/effective ceiling.
- Bump optimizer evidence protocol to `adaptive-rebuild-v7` for the corrected recovery/admission semantics.

## Live-study expectation

For the audited study, POST38 corrected STANDARD compute at the failure checkpoint to 78.0 normalized units. POST39 should recognize compatible F1 baseline repetitions when planning the required F2 canonical baseline, reserve approximately 48.458333 additional units rather than the full 58.875, and therefore calculate a software-recovery allowance of approximately 6.458333 units (plus a negligible floating-point guard). The allowance is scoped to that F2 canonical baseline. After it completes, the salvaged F2 layer candidate from trial 16 should be prioritized and reuse its already-complete raw F2 executions instead of re-running them.
