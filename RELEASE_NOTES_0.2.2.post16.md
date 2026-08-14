# llama-autotune 0.2.2.post16

Release date: 2026-08-10

## Independent-review correctness hardening

Post16 responds to the independent source-traced review performed after post15.
The release deliberately prioritizes evidence correctness and unattended-run safety
before starting the STANDARD phase of the existing Qwen3.6 study.

### OOM evidence is no longer a one-shot permanent wall

- Replace the bare `"oom"` substring classifier with explicit standalone/capacity
  signatures. Words such as `room`, `zoom`, and `bloom` cannot become OOM evidence.
- A first capacity OOM is provisional and schedules exactly one identical
  `oom_confirmation_retry`.
- Only a reproduced OOM from that confirmation retry enters the empirical memory
  boundary and deterministic-failure reuse path.
- The first OOM still consumes real normalized benchmark cost, but it does not consume
  a second optimizer candidate slot or convergence step; the retry result represents
  the candidate for phase/campaign trial caps.
- Provisional OOMs do not satisfy mandatory structural branch coverage.
- `gpu_layers` is part of the empirical memory branch, so a full-offload OOM no longer
  blocks a lower-offload configuration with otherwise identical batch settings.

### Measurement and racing correctness

- Cross-trial score confidence now uses the minimum common raw repetition count rather
  than cycling short vectors up to the longest vector.
- Promotion uses the configured practical-improvement fraction as an optimistic-vs-
  incumbent margin. Diversity winners remain exempt so genuinely different operating
  points are still preserved.
- Cache K/V search domains are intersected with enum values advertised by the exact
  llama.cpp binary whenever those enum values are discoverable.
- Drift anchors compare against the original fixed anchor instead of moving the
  reference with every new drift sample; diagnostic history is bounded to 64 values.

### Deterministic GPU safety telemetry

- ROCm temperature parsing records individual edge/junction/memory sensors and chooses
  a deterministic canonical safety temperature (edge first, then junction, then
  memory, then a deterministic fallback) instead of whichever JSON key happened to
  be encountered last.
- Missing UUID-to-card mappings now explicitly fall back to `card{runtime_index}`
  instead of collapsing selected-card filtering to an empty set.
- Existing post15 discovery snapshots are able to reconstruct the original
  HIP-runtime-index -> physical-Unique-ID mapping from persisted `rocminfo` and
  `rocm-smi` evidence. Resume rejects a physical GPU swap behind the same HIP index.
- CUDA containers set `CUDA_DEVICE_ORDER=PCI_BUS_ID` so NVIDIA runtime enumeration is
  deterministic with respect to physical PCI order.

### Persistence and contamination precision

- `workload_executions` contamination invalidation is now atomic-execution scoped.
  A contaminated repetition no longer invalidates every clean workload/repetition in
  the same trial. Clean executions remain reusable evidence.
- Non-repeatable PROPOSED trial insertion is idempotent across the checkpoint crash
  window; an existing matching PROPOSED row is returned instead of duplicated.
- SQLite is the authoritative event log. The root `events.jsonl` mirror is rebuilt
  atomically from committed SQLite event rows when a writer closes, so a rollback can
  make the mirror lag but cannot leave a phantom fsync'd event that never committed.

## Review recommendations intentionally not adopted blindly

The review suggested investigating additional llama.cpp parameters. Post16 does not
add `--defrag-thold` as a core search dimension because current upstream llama.cpp
marks the option deprecated. Likewise, fork-specific or insufficiently characterized
flags are not guessed into the search space: capability discovery must prove support,
and the optimizer should only search a parameter whose runtime semantics are modeled
well enough to compare safely.

The larger architectural suggestions (explicit multi-objective Pareto finalist
management, a model-based late-game acquisition function, and consolidation of the
legacy/modern evidence stores) remain candidates for later releases. They are not
required to correct the post15 findings addressed here.

## Compatibility with the current llm-lab study

Post16 adds no study configuration fields and does not change benchmark row parsing or
the benchmark execution protocol. On the supplied completed QUICK study:

- config fingerprint remains
  `f1d30ce601d4465864b87c877867b92e57b9cd0d9218c96f60a3cf6a678e6f5b`;
- environment fingerprint remains
  `43eaf4599c74c56edb4514b007e7a39631f56f0f3d6f559ba15885b44dd68a7f`.

The new runtime-to-physical-GPU topology guard is an additional authenticated resume
check. It can derive the original four-card mapping from the post13/post15 discovery
artifact without rewriting the established environment identifier.

Existing compatible QUICK measurements therefore remain available to STANDARD.
Optimizer decisions made from those measurements can change because post16 deliberately
fixes confidence, promotion, OOM-boundary, and contamination semantics.
