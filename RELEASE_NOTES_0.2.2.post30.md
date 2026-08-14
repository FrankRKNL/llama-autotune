# llama-autotune 0.2.2.post30

## Summary

post30 fixes the second budget-scheduler progress bug observed live while resuming the fixed-2GPU QUICK phase with post29.

post29 correctly deferred a candidate that could not fit the remaining normalized-cost budget, but its random-exploration fallback did not honor the per-pass excluded-fingerprint set. Because budget deferral deliberately removes the candidate from `seen` so it can be reconsidered later, the fallback could synthesize the exact same unaffordable candidate repeatedly. The live study produced 8,548 duplicate defer observations without starting the affordable F0 work behind it.

## Fixes

- Apply `excluded_fingerprints` to every `RacingOptimizer.propose()` path, including random-exploration fallback generation.
- Preserve work-conserving budget admission: unaffordable F1/F2 work cannot block affordable F0 branch coverage or adaptive refinement.
- Aggregate `budget-deferred-work.json` by stable work key instead of appending unbounded duplicate rows.
- Record `defer_count`, `first_seen_at`, `last_seen_at`, and total defer observations while keeping bounded unique event diagnostics.
- Retain deferred candidates on the durable frontier so later invocations/phases can reconsider them when budget allows.
- Preserve post28 fixed-2GPU policy and all post27 hard-cap guarantees.

## Compatibility

No score, comparison, adaptive-evidence, normalized-cost, tokenizer, benchmark, or fixed-GPU protocol identifier changes. Existing post28/post29 study evidence remains compatible. This is a scheduler/runtime progress fix.

## Validation

- 338 tests collected.
- 337 sandbox-runnable tests pass.
- The single unavailable sandbox test requires a real `llama-benchy` executable; the target llm-lab has llama-benchy 0.4.0.
- New post30 regression coverage reproduces the random-fallback exclusion failure and verifies affordable F0 work remains reachable behind unaffordable F1/F2 work.
