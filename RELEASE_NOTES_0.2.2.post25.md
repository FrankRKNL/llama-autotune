# llama-autotune 0.2.2.post25

Final hardening after the post24 forensic repair and captured-study replay.

## Fidelity-scoped baseline normalization

- Baseline-relative scores are now normalized against canonical baseline evidence
  from the **same fidelity/comparison lane** as the candidate. A later promoted
  baseline can no longer overwrite a lower-fidelity reference merely because the
  workload name is the same.
- Ambiguous unscoped baseline lookup fails closed when more than one baseline
  fidelity exists. Production scoring, sequential racing, and derived-score
  reconciliation all request an explicit candidate lane.
- The score protocol is bumped to
  `baseline-relative-composite-v3-fidelity-scoped`, forcing studies that were
  already opened under post24 to recompute affected derived scores from immutable
  raw measurements instead of retaining mixed-fidelity normalization.
- Score provenance now records the baseline fidelity and comparison signature in
  addition to the canonical baseline runtime fingerprint.

## Resume and compatibility hardening

- Minimal crash-recovery runners reconstruct immutable config, search space,
  phase policy, and study paths from persisted optimizer/database state before
  reconciliation.
- Explicit one-GPU selections are no longer overwritten by a broader
  `HIP_VISIBLE_DEVICES` value during search-space normalization.
- SQLite schema-migration backup names retain the historical `backup-vN-*`
  convention used by existing recovery tooling.

## Captured-study verification

The supplied QUICK capture was replayed on a copy. Post25 migration leaves raw
`workload_executions`, `workload_metrics`, artifacts, and environment snapshots
unchanged while rebuilding derived optimizer evidence. The canonical F0 and F1
baseline rows both normalize to exactly `1.0`; lower-fidelity candidates are no
longer measured against the later F1 baseline aggregate.

The original persisted optimizer RNG state was created by Python 3.12. The review
sandbox provides Python 3.13, and resume correctly fails closed rather than
silently restoring that RNG state under a different Python minor. Exact historical
queue/RNG continuation therefore still needs verification under Python 3.12 (or on
the target installation), while the database migration itself was verified
independently on a copy.

The full local test suite passes except for the environment-dependent test that
requires a real `llama-benchy` executable; that executable is not installed in the
review sandbox. All remaining tests pass, and source/tests compile successfully.
