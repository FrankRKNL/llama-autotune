# llama-autotune 0.2.2.post40

POST40 closes the final live STANDARD recovery gap discovered after POST39: a salvaged F2 candidate could have zero incremental benchmark cost after its canonical F2 baseline completed, yet the phase stopped at the nominal F0 cost floor before that evidence was scored.

## Fixed

- MissingBaselineEvidence recovery now reopens the **same salvaged trial row** once its exact-fidelity canonical baseline exists and all required compatible executions are already complete.
- Same-row recovery preserves the source trial's original fresh-evidence ownership and historical normalized compute cost exactly once; it does not create a duplicate recovery trial.
- Reopened recovery work is treated as an already-admitted resume, so phase/study cost caps cannot strand already-paid evidence before scoring.
- The convergence marker for a same-row rescore re-credits the source trial's own committed objective executions exactly once; no new executions are claimed.
- The scheduler now allows persisted frontier work whose **incremental** cost fits below the nominal F0 floor, including zero-cost reuse-only tail work, before declaring a cost-exhausted phase complete.
- Recovery targets are materialized from the durable SQLite recovery allowance if optimizer-state rebuild/loss removed them from the in-memory queue.
- Running trial cost reporting now uses a durable reuse-aware `normalized_cost_reserved` value rather than pessimistically charging the full fidelity cost while `normalized_cost_actual` is not yet available.
- Phase/study normalized-cost accumulators are recomputed from authoritative SQLite after terminal transitions, preventing double charging when a superseded source row is reopened and completed in place.

## Expected live-study recovery

For the audited STANDARD study after POST39 trial 17:

- trial 16 is `superseded`, F2 layer, with 16 clean committed executions and `normalized_cost_actual ~= 48.458333`;
- trial 17 is the completed F2 tensor baseline with score 1.0 and `normalized_cost_actual ~= 48.458333`;
- STANDARD is completed at the effective recovery budget `~126.458333`.

On POST40 resume, trial 16 should be reopened **in place** for score-only recovery, perform zero new `workload_executions`, score against trial 17, and return to a successful terminal state. The effective STANDARD compute total must remain unchanged. The phase may then complete normally and DEEP can consume the recovered F2 comparison.
