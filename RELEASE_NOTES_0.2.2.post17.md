# llama-autotune 0.2.2.post17

Post17 is a review-consolidation and evidence-interpretation hardening release.
It keeps the post15/post16 lifecycle, OOM confirmation, deferred long-context
sentinel, Docker ownership, tokenizer and near-full qualification contracts.

## Correctness and statistical changes

- Composite confidence now uses a workload-stratified bootstrap instead of
  truncating every workload to the global minimum repetition count.
- The conservative `repetitions` field still reports the least-supported
  positive-weight workload; per-workload confidence intervals and repetition
  counts are persisted separately.
- Existing successful trial confidence is migrated from persisted workload
  evidence on resume; no benchmark is repeated solely for this migration.
- The physical GPU topology guard now fails closed when an earlier mapping can
  no longer be authenticated, including a missing GPU.
- Optimizer state v2 records the Python major/minor version that owns the
  serialized `random.Random` state. State v1 remains readable for post16 resume.
- Diversity rescue ignores zero-weight workloads and requires at least a 5%
  workload-component lead rather than a one-percent/noise-level edge.
- Catastrophic sequential pruning prefers persisted raw run vectors over scalar
  means when both are available.
- The correctness sentinel also retries a length-limited first response with its
  expanded fallback budget.
- `mlock = false` emits `--no-mlock` only if the exact runtime advertises it.
- Cleanup writes a two-stage journal so a crash after container removal does not
  leave the only cleanup artifact ambiguous.

## Reporting

- `workload-confidence.csv` and `workload-confidence.jsonl` expose per-workload
  uncertainty and evidence depth.
- Qualification blockers are shown separately from generic execution failures.
- A failed post-score long-context sentinel is persisted explicitly as a
  qualification exclusion while remaining weight-zero in the performance score.

## Deliberately not changed

The consolidated expert reviews also proposed Optuna/TPE/GP, Hyperband/BOHB,
warm container pools, static VRAM prediction, broader study generalization and a
large `study.py` split. These are useful experiments or architectural work, but
none is safe to activate merely from review prose before simulation/replay and
benchmark validation. Post17 therefore does not change the authoritative racing
backend or the existing study configuration/environment fingerprints.
