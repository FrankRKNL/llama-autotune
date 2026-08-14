# llama-autotune 0.2.2.post32

post32 fixes the remaining resumed-QUICK scheduler starvation observed live after post31.

## Root cause fixed

post31 introduced a DB-aware `propose_frontier()` path where durable queued work is meant to outrank stale provisional optimizer `seen` markers. However `propose_frontier()` first called `prioritize_queue()`, whose `_compact_pending_queue()` still dropped any non-repeatable queued candidate whose fingerprint was already in `seen`. This could remove affordable mandatory F0 `split_mode=layer` / `split_mode=row` work before the frontier scan reached it, leaving the phase running with no container while an expensive F1 remained budget-deferred.

## Changes

- `prioritize_queue()` now supports an explicit `durable_pending_authoritative` mode used only by `propose_frontier()`.
- In that mode, unique durable queued work is preserved and stale/provisional `seen` markers are cleared before the DB-aware runner evaluates exact reuse/failure and budget admission.
- Normal optimizer proposals retain the previous `seen` semantics, preserving crash-recovery duplicate protection.
- Queue duplicate and tensor-refinement compaction remain active in durable-frontier mode.
- Existing database duplicate/failure reuse remains authoritative for completed work.
- No score, comparison-evidence, adaptive-evidence, tokenizer, GPU-topology, benchmark, or normalized-cost protocol identifiers change.

## Live regression shape

With QUICK remaining cost `9.458333`, expensive F1/F2 work may be blocked while F0 `layer`/`row` branch seeds remain affordable. Even if those durable candidates carry stale `seen` marks, post32 preserves them through priority/compaction and makes them reachable by `propose_frontier()`.
