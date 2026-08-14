# llama-autotune 0.2.2.post19

Post19 is a scheduler-hardening release for progressive multi-fidelity studies.

## Why this release exists

Post18 could correctly recover a balanced-pruned objective specialist as
`pareto_diversification`, but restored FIFO order could leave that F2 candidate behind
dozen(s) of older F1/F0 proposals. On a phase with a finite normalized-cost budget, the
important higher-fidelity evidence could therefore starve and never execute.

## Changes

- Adds deterministic information-priority queue ordering.
- Protects safety/recovery proposals first.
- Prioritizes the current balanced incumbent's earned promotion.
- Prioritizes recovered Pareto/objective-diversity promotions next.
- Prioritizes the higher-fidelity baseline before ordinary breadth.
- Orders remaining earned promotions by fidelity and parent score.
- Keeps F1 breadth/refinement ahead of the old F0 tail, but behind earned F2 evidence.
- Uses remaining phase normalized-cost as a budget-pressure signal.
- Budget pressure is not a hard admission gate because exact workload reuse can make
  actual incremental cost much lower than full-fidelity planned cost.
- Writes `optimizer-queue-priority.json` at phase reconciliation for auditability.
- Dry-run uses the same phase-budget-aware priority policy as a real run.

## Compatibility

No study configuration, environment, parser, workload, model, tokenizer, or benchmark
protocol fingerprint is changed by post19. Existing post18 evidence remains reusable.
