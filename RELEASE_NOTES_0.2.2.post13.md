# llama-autotune 0.2.2.post13

Release date: 2026-08-10

## Status

This complete hardening release contains the source tree, tests, documentation,
lock files, wheel, source distribution, transactional installer, and checksums.
It supersedes post12 for new installations.

The July `0.2.4` archive belongs to the earlier release line. The August
`0.2.2.postN` line contains the later lifecycle, study-repair, watch,
supervision, environment-fingerprint, and continuation work used by the current
llm-lab study. Post13 keeps that study format compatible while deliberately
requiring changed benchmark-parser semantics to collect fresh evidence.

## Main corrections

- Drift anchors now perform a real current-trial remeasurement; historical
  samples cannot satisfy or dilute them.
- Incorrect, excluded, contaminated, and partial-parent executions are never
  left in a reusable completed state. Matching schedule entries can be retried
  safely.
- The parser and execution protocol participate in evidence compatibility.
- Multi-GPU tensor splits and MTP device references are normalized against the
  devices actually exposed to the container.
- Validation rejects duplicate workloads, non-finite numbers, invalid tensor
  splits, unknown profiles/phases, and malformed candidates before execution.
- Docker cleanup and local durable writes handle interruption and race windows
  without weakening ownership rules.
- Installation uses an exclusive lock, cleans interrupted post13 runtimes, and
  installs a fully hashed dependency set before the exact wheel.

Post12's runtime-only tokenizer confirmation remains available:

```bash
llama-autotune optimize \
  --study-dir STUDY \
  --phase standard \
  --dry-run \
  --confirm-tokenizer-library-change
```

The same flag is accepted by `resume`. It never accepts changed token IDs or a
different deterministic self-test.

## Compatibility and operation

- Existing study databases and artifacts remain in place.
- `study.toml` must retain its original fingerprinted value.
- Schema v7 preserves valid completed evidence and raw artifacts. It converts
  only already-unusable completed rows and their matching schedule positions.
- The first post13 command that opens an older study writes the normal
  pre-migration SQLite backup before applying schema v7.
- Post13 workload fingerprints prevent changed parser semantics from reusing
  older raw benchmark rows as exact evidence.
- Installing the release does not resume a paused study.
- The target-host GPU/PCIe stability issue remains an operational boundary; do
  not resume until that host is considered safe.
