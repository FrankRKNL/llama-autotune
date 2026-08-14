# llama-autotune 0.2.2.post26

post26 is a focused expert-review hardening release on top of post25. It deliberately
does **not** implement review claims that were contradicted by the source (for example,
workload weights are already part of comparison signatures, and exact raw workload
evidence reuse across fidelity remains intentional when all reuse fingerprints and
required repetition counts match).

## Correctness fixes

### Lane-local convergence

post25 stored patience per comparison lane but used the maximum lane counter as the
actual phase stop gate. A stagnant F0 lane could therefore satisfy patience while a
higher-fidelity lane with enough evidence was still improving. post26 reconstructs
convergence from durable rows, requires the minimum evidence count inside one lane, and
selects the highest-fidelity eligible lane as the governing convergence lane.

### Honest adaptive evidence maturity

One observation is now explicitly `observed`, not `learned`. The first observation may
still schedule one local neighbour so the system can acquire a comparison. Once two
values exist, both leading contenders must reach `ordered_confirmation_runs` before
the explorer can emit learned outward/bracket refinement. This prevents one noisy F0
comparison from starting a long coordinate walk.

### Interaction trials are not marginal evidence

A child that changed more than one ordered parameter relative to its parent no longer
updates a one-dimensional OrderedExplorer. This prevents joint effects such as
`batch_size × ubatch_size` from being falsely blamed on whichever parameter happened
to be visited first. The raw trial and score remain fully usable elsewhere.

### Diagnostic and sentinel lane hygiene

Diagnostic-only controls no longer contribute to phase convergence evidence.
Incumbent-child sentinel detection now evaluates the parent against its own exact
fidelity/comparison lane instead of a numerically incomparable global score. Optional
sentinel budget reservation also counts comparable evidence in the candidate's lane,
so mixed-fidelity totals cannot under-reserve the cheap trials needed for convergence.

### Safer MTP coordinate learning

MTP ordered parameters only update adaptive coordinate evidence when persisted MTP
evidence verifies that speculative decoding actually ran. Their adaptive utility is
generation throughput rather than the balanced composite. This is a proposal-learning
change only; balanced scoring and qualification semantics are unchanged.

## Observability

Live progress now shows the fidelity of the evidence lane governing patience, exposes
per-lane convergence statistics, and reports whether each adaptive slice is merely
observed or comparison-ready. Existing post25 optimizer state is intentionally treated
as stale derived evidence (`adaptive-rebuild-v4`) and rebuilt from durable outcomes on
resume; raw benchmark evidence is not rewritten.

## Explicitly rejected review claims

- Comparison signatures already include workload name, weight, fidelity, repetition
  target, content/cache semantics, and workload type. No post26 signature rewrite was
  made for the claimed missing-weight bug.
- Cross-fidelity reuse of an *identical workload measurement* remains intentional when
  effective candidate, environment, benchmark definition, and required repetition
  count all match. Fidelity itself is a budget/evidence level, not automatically a
  different physical measurement.
- The reported 5/5/3 raw-metric modulo example does not cycle because scoring uses the
  common minimum repetition count. No unsupported fail-closed change was made there.

