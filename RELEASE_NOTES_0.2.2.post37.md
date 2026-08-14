# llama-autotune 0.2.2.post37

POST37 fixes STANDARD phase-entry frontier ordering discovered by the live POST36 safety-gated start.

## Fix

Mandatory branch seeds that earned a next-fidelity continuation are now treated as protected strategic evidence. Their continuation is scheduled before deeper baseline/incumbent jumps, including when the historic max-fidelity budget-pressure signal is active.

This preserves progressive information gathering: a strong F0 `layer`/`row` branch is validated at F1 before STANDARD spends a large fraction of its budget on F2 baseline work.

The rule is provenance-based, not trial-ID- or split-name-hardcoded: it recognizes a `PROMOTION` whose persisted parent candidate was a `BRANCH_SEED`.

Ordinary lower-fidelity promotion tails retain the existing POST20 budget-pressure behavior.

## Live regression reproduced

The audited frontier shape was:

- F2 baseline, parent 2, tensor
- F1 promotion, parent 4, layer
- F1 promotion, parent 5, row

POST36 chose F2 first because the F2 baseline and F1 incumbent branch shared a priority lane and the lane tie-break preferred higher fidelity.

POST37 orders the same durable evidence as:

1. F1 layer parent 4
2. F1 row parent 5
3. F2 baseline parent 2

and protects row after layer completes even if budget pressure becomes active.
