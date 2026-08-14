# llama-autotune 0.2.2.post14

Release date: 2026-08-10

## Sequential evidence-aware pruning

Post14 adds conservative intra-trial early stopping without changing the study
configuration schema or benchmark evidence contract.

- Benchmark executions remain atomic: an in-flight request is never cancelled
  because of a partial token-rate observation.
- The existing randomized repetition-block schedule is now used as a decision
  boundary.  Pruning is considered only after a complete block, so all workloads
  represented in that round have finished.
- A catastrophic one-round gate can reject an obviously pathological candidate
  when, on every scored workload, both generation and prompt throughput are no
  more than half the incumbent while latency has no advantage.
- Ordinary early pruning uses the existing confidence-bound rule after the
  configured `minimum_repetitions_for_prune` has been reached on every scored
  workload.  Evidence is truncated to a common repetition count before scoring,
  preventing unequal promoted/new-workload histories from manufacturing extra
  confidence.
- `preserve_diverse_finalists` remains authoritative: a material per-workload
  advantage vetoes composite early pruning.
- Baselines, controls, drift anchors, confirmation, regression verification, and
  stress trials are never sequentially pruned.
- Skipped schedule positions are persisted as `skipped`, actual versus avoided
  normalized cost is recorded, and each early-pruned trial writes
  `sequential-pruning.json` plus structured resource-summary evidence.

## Compatibility

Post14 intentionally adds no new study-config fields.  The canonical config
fingerprint therefore remains compatible with post13 for the same TOML.  The
benchmark parser/protocol identifier remains `0.2.2.post13` because parsing and
measurement semantics did not change; post14 changes only optimizer scheduling.
Existing valid post13 benchmark executions can therefore remain evidence.

As always, stop the currently running optimizer cleanly before replacing its
runtime.  Installation itself never resumes a study.
