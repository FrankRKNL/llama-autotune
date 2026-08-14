# llama-autotune 0.2.2.post20

Post20 is a narrow scheduler-priority correction discovered by validating post19 against the live STANDARD study.

## Why this release exists

Post19 correctly moved the F2 child of the F1 balanced incumbent to the front, but a lower-fidelity F1 child of the F0 incumbent could still share the protected incumbent lane. In the live queue this produced:

1. F2 balanced incumbent (parent 35)
2. F1 child of F0 incumbent (parent 16)
3. F2 Pareto generation specialist (parent 36)

Under phase-budget pressure that still risks starving the protected F2 frontier.

## Changes

- When `budget_pressure=true`, protection is target-fidelity aware.
- Safety/recovery remains first.
- At the phase maximum fidelity, order is: incumbent promotion, Pareto diversification, baseline, other earned promotions.
- Only after that protected frontier may lower-fidelity incumbent promotions and breadth run.
- Budget pressure remains a soft priority signal, not a hard admission gate.
- Adds a regression with a real F0 incumbent and F1 incumbent so the live ordering cannot regress.

## Compatibility

No study configuration, environment, benchmark parser, workload, tokenizer, model, or scoring protocol changes. Existing post18/post19 evidence remains reusable and no new study is required.
