# llama-autotune 0.2.2.post36

POST36 fixes a convergence-evidence defect found by the forensic review of the completed QUICK phase.

## Root cause

`regression_verification` and `finalist_confirmation` were repeatable proposal rows, but the execution planner only forced fresh workload executions for `drift_anchor`. A confirmation could therefore reuse every compatible prior workload execution, add zero new measurements, receive the same score again, and still count as a new informative convergence observation. That inflated minimum-evidence and no-improvement patience and could produce a false `credible convergence` stop.

## Fixes

- `drift_anchor`, `regression_verification`, and `finalist_confirmation` now force fresh non-sentinel workload measurements.
- Zero-weight long-context sentinels remain independently reusable and never count by themselves as fresh objective convergence evidence.
- Every new trial persists a `fresh-objective-execution-v1` marker with fresh objective and total execution counts.
- Existing POST35 studies are interpreted immediately from `workload_reuse`; on the next real resume, DB-backed migration reconstructs exact markers from durable workload-execution rows.
- Reuse-only rows no longer advance:
  - minimum informative evidence;
  - no-improvement patience;
  - ordered/adaptive parameter learning;
  - tensor-split refinement learning;
  - drift-anchor cadence;
  - incumbent/parent selection;
  - score-derived promotion recovery.
- Historical reuse-only confirmation rows that were promoted/pruned without new evidence are neutralized to `completed`; qualification derived solely from such rows is invalidated. Raw benchmark/reuse evidence is retained and an online SQLite backup is created by the existing migration path.
- Optimizer protocol rebuilds restore every *fresh* durable `PROMOTED` continuation, not only the single best incumbent. This preserves both the audited `layer` and `row` next-fidelity branches while excluding the reuse-only false promotion.
- `watch`, report/status, and StudyRunner now share the same lane-local convergence statistics.
- A completed historical phase whose old `credible convergence` reason no longer satisfies the corrected gates is explicitly flagged rather than silently presented as still valid.

## Audited QUICK study expectation

For `qwen36-rocmfpx-fixed2-post28-20260812T152202`, the corrected interpretation is:

- F1 fresh informative observations: 2;
- F0 fresh informative observations: 6 (not 10);
- F0 no-improvement patience: 5 (not 9);
- reuse-only trials 7, 8, 10 and 12: excluded from convergence;
- no lane satisfies QUICK `minimum_trials=10`, so the historical `credible convergence` stop is not supported under POST36;
- the strong F0 `layer` and `row` branches remain valid evidence and must remain available for higher-fidelity promotion.

POST36 does not discard valid QUICK measurements and does not require recreating the study.
