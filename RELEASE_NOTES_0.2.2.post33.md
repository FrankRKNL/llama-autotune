# llama-autotune 0.2.2.post33

## StudyRunner resume starvation fix

Live post32 acceptance proved that the optimizer could remain `running` for minutes with no managed container and no new SQLite trial while affordable F0 `split_mode=layer` / `split_mode=row` branch seeds were visibly present in the persisted queue.

The root cause was earlier than `propose_frontier()`: during `_run_with_dataset()` startup, `compact_pending_branch_seeds()` internally called `prioritize_queue()` with normal optimizer `seen` semantics, and a second startup `prioritize_queue()` call also used the default mode. On a resumed study, queued candidates can carry stale/provisional `seen` markers from interrupted/deferred scheduling. Those startup passes could therefore delete durable queued F0 branches before the post32 DB-aware frontier scan ever ran.

post33 fixes both startup paths:

- `compact_pending_branch_seeds()` accepts `durable_pending_authoritative` and propagates it to queue prioritization/compaction.
- The StudyRunner resume path calls branch compaction with `durable_pending_authoritative=True`.
- The subsequent startup priority pass uses the same durable-pending semantics.
- `prioritize_queue()` now reports `cleared_stale_seen` for auditable startup diagnostics.
- Normal optimizer-only semantics remain unchanged; durable pending authority is scoped to the DB-aware StudyRunner resume path, where SQLite duplicate/reuse/failure checks remain authoritative.

## Regression coverage

A new integration regression executes `StudyRunner._run_with_dataset()` against a real SQLite `StudyDatabase` with the live failure shape:

- QUICK remaining normalized cost: `9.458333333333336`
- expensive F1/F2 work ahead of F0 work
- F0 `layer` and `row` branch seeds queued
- all queued fingerprints carrying stale/provisional `seen` markers

The test only stubs external container execution/recovery. Startup compaction, queue priority, budget admission, frontier selection and SQLite trial proposal are real. The test passes only after a real F0 `branch_seed` trial row is created in SQLite.

The exact pre-post33 startup call was also reproduced against post32: after `compact_pending_branch_seeds()` the queue became empty and both `layer` and `row` were absent. post33 preserves them.

No score, comparison, adaptive-evidence, normalized-cost, GPU-topology or benchmark protocol is changed.
