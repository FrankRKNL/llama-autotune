# llama-autotune 0.2.2.post42

POST42 is the evidence/accounting/scheduler hardening release required before spending
high-fidelity DEEP compute. It preserves legacy study rows and places corrected
interpretation in versioned, auditable derived state.

## Evidence and cache semantics

- Cache outcomes distinguish confirmed, inferred, unconfirmed, explicit fallback/full
  reprocessing, and protocol failure.
- Direct fallback evidence overrides protocol inference.
- Cache-specific scoring accepts only semantically valid cache evidence; historical
  rows are never falsified and can be reclassified through reconciliation.

## Physical compute accounting

- Schema v9 stores an append-only physical-compute overlay while retaining legacy
  logical/token-equivalent fields.
- Admission uses physical compute and includes mandatory benchmark protocol legs,
  cached-prefix prefill/fallback work, correctness/structured probes, sentinels, and
  actual missing repetitions.
- Compatible reused evidence is not charged again and avoided physical work is kept
  distinct.
- Near-full prompt targets are resolved from the immutable tokenizer/chat-template
  contract and are shared by planning, costing, and execution.

## Scheduling and safety

- One promotion-eligibility predicate is used by normal and recovered promotion paths.
- Sentinel evidence is semantically matched against effective candidate/environment
  identity and append-only attempt history.
- High-fidelity baseline admission is comparison-set aware and reserves protected
  challenger/sentinel cost atomically. Cheap F0/F1 work cannot consume that reserve.
- Durable raw-axis Pareto lineage protects meaningful specialists across generations.
- Recovery allowances are target-scoped and consumed when the scoped recovery is
  durably complete.

## Statistics and policy

- Required workloads/metrics fail closed.
- Configured outlier/robust aggregation feeds the point estimator consistently.
- Uncertainty output no longer calibrates a simulated median onto the point score and
  does not claim inferential coverage unsupported by sparse/noninterleaved evidence.
- GPU thermal policy can distinguish edge, junction/hotspot, and memory temperatures.

## Migration and operations

- `llama-autotune reconcile-study --study-dir ... --output-copy ...` performs
  versioned, idempotent, copy-first POST42 derived-state reconciliation.
- `llama-autotune extend-budget ...` adds an auditable budget extension without
  editing the original study configuration/fingerprint.
- Zero-new-execution rescoring performs no inference or server launch.
- Reuse audit events now have deterministic idempotency keys and optional target-trial
  linkage so repeated resume does not amplify identical history.

## Compatibility

- Existing POST41 raw benchmark evidence remains preserved.
- Database schema is upgraded in place only when explicitly opening a writable study;
  acceptance/reconciliation should be performed on a copy first.
- llama-benchy 0.4.0 remains the supported benchmark-client contract.

No DEEP campaign is run by installation or reconciliation.

## Real POST41 acceptance (2026-08-14)

The supplied `post41-standard-forensics-v2-20260813-160730` bundle was validated against
its 473-entry SHA256 manifest and replayed only through disposable copies.

Key results:

- legacy persisted normalized cost: `174.70833333333334`;
- reconciled physical-compute cost: `660.9939778645834`;
- trial 16 historical layer score: `1.6547506444865259`;
- trial 16 corrected non-cache score: `1.6637622713151023`;
- trial 17 tensor baseline remains `1.0`;
- six trial-16 cache executions are `unconfirmed` and six trial-17 executions are
  explicit `fallback`; none is valid cache-specific evidence;
- F2 comparison coverage after semantic cache exclusion is `0.8837209302325582`, above
  the configured `0.8` minimum because the cache workloads are explicitly optional;
- trial 16 and 17 qualification is satisfied by semantic long-context execution IDs 59
  and 70 respectively;
- reconciliation is idempotent for unchanged raw evidence;
- repeated optimizer reconstruction produces the same six-entry DEEP frontier;
- the original DEEP=240/global=500 configuration rejects the F3 baseline before launch;
- an atomic F3 tensor/layer reservation is `685.4801432291666` conservative normalized
  physical units in the forensic protocol model;
- under a tight budget equal to that reserve, an unrelated F0 proposal is rejected and
  cannot consume comparison funds.

The corrected frontier is:

1. F0 conservative layer baseline/control;
2. F0 defaults control;
3. F0 tensor diagnostic control;
4. row -> F2 Pareto-diversification continuation (parent trial 15);
5. tensor -> F3 canonical baseline (parent trial 17);
6. layer -> F3 protected balanced challenger (parent trial 16).

The row branch should be retained through **F2 first**, not dropped and not pre-authorized
through F3. Its F2 evidence should determine whether its generation-throughput advantage
survives the longer/code workloads.

For the existing study, a conservative full DEEP plan including the three controls, row
F2, F3 tensor/layer comparison, F4 tensor/layer continuation, and winner-sentinel reserves
is approximately `1498.06234` additional units. The operational recommendation is:

- effective DEEP budget: **1600** (`+1360` over the immutable configured 240);
- effective global study budget: **2300** (`+1800` over the immutable configured 500).

The extra headroom is intentional because the exported forensic bundle does not contain
the immutable tokenizer/template files needed to reproduce the live token contract byte
for byte. On the real llm-lab, POST42 `doctor` must resolve those pinned files and remain
green before DEEP is resumed.

Historical cached-prefix rows require a future targeted cache validation if cache reuse is
an operational objective. They must not be claimed as cache-hit evidence. The existing F2
balanced topology conclusion does not depend on them.
