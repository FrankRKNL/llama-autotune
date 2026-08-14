# llama-autotune 0.2.2.post21

Post21 hardens multi-profile racing after the live STANDARD campaign showed that a
`pareto_diversification` row-split candidate could be admitted for its generation
throughput, then be sequentially pruned again by the balanced composite objective at
higher fidelity.

## Changes

- Pareto candidates use objective-lane-aware sequential pruning. The candidate is
  compared with the same-fidelity frontier on generation throughput, prompt throughput,
  and configured latency, and is protected while its strongest lane remains within the
  diversity margin.
- Catastrophic all-objective domination remains an unconditional early-prune safety gate.
- Final racing no longer balanced-prunes a candidate that is a material objective-axis
  diversity winner.
- Pareto identity is preserved across fidelity promotions.
- Sequentially-pruned post20 Pareto trials are recovered as same-fidelity
  `pareto_continuation` work. Existing workload executions are reused; only skipped
  repetitions are measured.
- Continuation recovery is idempotent and is not scheduled when the same candidate
  fingerprint has already completed successfully or is already pending.
- Queue priority treats a Pareto continuation as recovery work so it cannot starve behind
  ordinary exploration in the next phase.

## Compatibility

No benchmark definition, workload, model, tokenizer, Docker image, or scoring protocol is
changed. Existing study/config/environment fingerprints remain valid. Historical pruned
records are retained; continuation creates a new trial rather than rewriting history.
