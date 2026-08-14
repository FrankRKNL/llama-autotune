# POST42 real POST41 acceptance result

**Verdict:** READY FOR DEEP **after** applying the audited budget extensions and after a
final live `doctor` on the llm-lab resolves the pinned tokenizer/template contract.

No DEEP benchmark was run during acceptance.

## Preserved study evidence

- The supplied forensic ZIP validates against all 473 entries in its SHA256 manifest.
- The raw POST41 rows were not rewritten during copy acceptance.
- Trial 17 remains the F2 tensor canonical baseline at `1.0`.
- Trial 16 remains the balanced layer winner; excluding invalid cache-specific evidence
  changes its derived score from `1.6547506444865259` to `1.6637622713151023`.
- Trial 15 remains the row generation-specialist branch and is retained through F2.

## Truthful cache evidence

Twelve historical cache-specific executions are no longer treated as successful cache
reuse: six are explicit fallback/full reprocessing and six are unconfirmed. The two cache
workloads are optional in the immutable study configuration, so the F2 comparison remains
valid with `0.8837209302325582` comparable weight versus the configured `0.8` floor.

## Qualification

The old raw `qualified` fields remain historical. Derived POST42 qualification resolves
the pending sentinel state through semantically compatible long-context evidence:

- layer trial 16 -> execution 59;
- tensor trial 17 -> execution 70.

Both therefore pass the centralized promotion eligibility policy without recovery bypass.

## Physical compute

The legacy ledger reported `174.70833333333334` normalized units. Reconciliation of
server/process logs and provenance-labelled conservative reconstruction yields
`660.9939778645834` physical-compute units already spent. The original global cap of 500
is therefore already exhausted under the corrected resource definition.

## Corrected DEEP frontier

1. F0 conservative layer control;
2. F0 defaults control;
3. F0 tensor diagnostic control;
4. row -> F2 Pareto continuation (trial 15);
5. tensor -> F3 canonical baseline (trial 17);
6. layer -> F3 protected challenger (trial 16).

Two independent resume reconstructions produced queue signature
`871fb0de89c0442ec0db4ab26a76eda2761496d15da92d637dd0b1194f7a1905`.

## Atomic comparison proof

With the original DEEP=240/GLOBAL=500 budgets, the F3 tensor baseline is rejected before
execution. In the conservative forensic physical-token contract the protected tensor/layer
F3 set reserves `685.4801432291666` units including possible winner-sentinel work. With a
budget set exactly to that reserve, an unrelated F0 candidate is denied after the
reservation is created, proving cheap work cannot consume the protected set.

## Recommended budgets

The conservative current-frontier plan is approximately:

- three F0 controls: `14.5537109375`;
- row -> F2: `252.01025390625`;
- protected F3 pair including winner-sentinel reserves: `685.4801432291666`;
- protected F4 pair including winner-sentinel reserves: `546.0182291666667`;
- total additional DEEP ceiling usage: `1498.0623372395835`.

Recommended effective caps:

- **DEEP 1600** -> append-only extension **+1360**;
- **GLOBAL 2300** -> append-only extension **+1800**.

This leaves about 101.94 phase units and 140.94 global units of conservative headroom.
The real llm-lab must still run POST42 `doctor` because the forensic export omitted the
immutable tokenizer/template bytes; the production planner intentionally refuses to guess
them.

## Remaining targeted validation

Historical cache rows should be rerun only as a separate targeted validation if prefix
cache performance is operationally important, and only with a runtime proven capable of
the intended Qwen3.6 cache state reuse. They are not needed to preserve the current
balanced topology conclusion and do not block DEEP under this study's optional-cache
contract.
