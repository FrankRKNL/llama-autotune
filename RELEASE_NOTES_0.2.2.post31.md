# llama-autotune 0.2.2.post32

post31 fixes resumed-phase scheduler starvation observed live after post30.

## Root causes fixed

- Restored optimizer state can contain queue pollution from earlier budget-defer loops.
- A queued non-repeatable candidate can also carry a stale provisional `seen` marker; queue compaction then silently makes the pending work unreachable.
- Resumed scheduling previously mixed durable frontier draining with generative fallback proposal logic, making it hard to guarantee that affordable queued F0/mandatory work is reached before new proposals.

## Changes

- Restore-time frontier reconciliation removes duplicate non-repeatable queued candidates and clears stale `seen` markers for candidates that remain durably queued.
- New `propose_frontier()` primitive drains only persisted queue work and never synthesizes fallback/random proposals.
- Study scheduling is frontier-first: persisted work is exhausted/skipped under the per-pass budget exclusion set before adaptive/random fallback is consulted.
- Existing database duplicate/failure reuse remains authoritative, so clearing stale provisional `seen` markers cannot cause completed exact work to be benchmarked twice.
- No score, comparison-evidence, adaptive-evidence, tokenizer, GPU-topology, or normalized-cost protocol identifier changes.

## Live regression shape

With phase remaining cost `9.458333`, two F1 refinements and an F2 baseline may be unaffordable while F0 `split_mode=layer` and `split_mode=row` branch seeds remain queued. post31 guarantees those durable F0 candidates remain reachable.
