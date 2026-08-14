# llama-autotune 0.2.2.post38

POST38 is a recovery/hardening release for the failed STANDARD F2 transition observed on the live fixed-2-GPU study.

## Fixed

- A scored non-baseline candidate may no longer execute until a canonical baseline exists at the same fidelity for every scored workload required by that fidelity.
- The prerequisite remains enforced after budget deferral/exclusion, so skipping an unaffordable F2 baseline cannot expose an F2 promotion behind it.
- Late scoring/qualification failures now persist normalized cost reconstructed from already committed workload executions.
- Existing POST37 `MissingBaselineEvidence` failures are migrated to `superseded`, preserving all raw workload executions for compatible reuse while excluding the failed row from racing and convergence.
- Recovered candidates are returned to the durable frontier once and remain behind their prerequisite baseline.

## Live-study expectation

For the audited study, trial 16 contains 16 valid committed workload executions. POST38 reconstructs its actual normalized cost as 48.45833333333334, preserves those executions, and removes the erroneous full-F2 fallback accounting. The corrected STANDARD cost at that checkpoint is 78.0.

POST38 deliberately does not silently increase configured phase/study hard budgets. If the canonical F2 baseline cannot fit the remaining STANDARD budget, it is deferred and any dependent F2 promotion is also blocked rather than executed unscorably.
