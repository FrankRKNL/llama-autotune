# Repository audit and 0.2.2.post13 hardening decision

## Post13 full-code audit — 2026-08-10

The complete source, tests, configuration loader, conditional search space,
benchmark parser, randomized scheduler, evidence reuse, lifecycle recovery,
Docker ownership cleanup, SQLite migrations, reporting, CLI, installer, lock
file, and CI workflow were reviewed again. The review found several cases where
an individual component was conservative, but their interaction could still
admit stale evidence or make a retry less reliable.

Post13 corrects those interactions:

- drift anchors always execute one fresh sample for the current trial and score
  only that fresh row;
- a failed, incorrect, excluded, interrupted-parent, or externally
  GPU-contaminated execution is stored as non-reusable `invalid` evidence;
- contaminated completed schedules are failed and may be re-armed under a clean
  retry trial without colliding with the previous repetition index;
- parser and execution-protocol versions are part of workload compatibility, so
  old raw rows cannot silently satisfy changed correctness semantics;
- tensor splits remain attached to multi-GPU baselines, are normalized to the
  actual selected GPU count, and MTP draft devices are remapped to the logical
  container-visible device set;
- malformed candidates and configuration values fail validation cleanly rather
  than escaping as incidental exceptions or non-finite values;
- Docker teardown handles disappearance races while retaining exact ownership
  checks, and partial file/JSONL writes are made durable;
- the installer is single-writer and transactional, validates its bundle, and
  uses a hash-locked transitive dependency export.

Schema v7 is a conservative normalization migration. It changes only completed
rows that already prove themselves unusable and their matching schedule rows;
valid completed evidence and raw artifacts are preserved. The workload
protocol fingerprint intentionally prevents post12 evidence from being treated
as byte-for-byte equivalent to post13 parsing.

## Post12 completeness supplement — 2026-08-10

The canonical post12 wheel differs from the post11 source package in exactly
three modules: `__init__.py`, `cli.py`, and `study.py`. This complete post12
release incorporates those exact files, adds release documentation,
installation safety, and a regression test for the new CLI flag, and preserves
all study/database compatibility behavior.

## Post11 incident supplement — 2026-08-10

The post10 quick campaign ended with no optimizer process or owned container,
while SQLite still recorded quick, trial 26, and one workload execution as
`running`. Three schedule positions also remained pending for terminal trials.
This is treated as an unclean process boundary, not as successful evidence and
not as permission to delete history.

Post11 adds a separate recovery transaction. It first requires the study lock
to be free and refuses any remaining managed container. It then preserves raw
artifacts, excludes partial-trial samples from reuse, reconciles terminal
states and schedule rows, and records an auditable recovery and phase-stop
event. The installer additionally creates both a full study archive and an
online SQLite backup. No score, successful trial, clean execution, or optimizer
state from the completed quick candidates is rewritten.

The status defect was independent: `phase_trial_counts` counted every row,
including infeasible proposals, while the optimizer budget uses attempted
trials. Post11 exposes both numbers with unambiguous labels.

Date: 2026-07-26  
Audited baseline: llama-autotune 0.2.1  
Resulting release: llama-autotune 0.2.2

## Pre-change evidence

The complete 0.2.1 tree was inspected before modification: configuration,
SQLite schema/migrations, CLI, optimizer, workload/sample promotion, Docker
lifecycle, tokenizer discovery/resume, llama-benchy adapter and installed
0.4.0 package source, metric/report parsers, cached workload construction,
sentinel scheduling, telemetry persistence, confirmation ordering, stress
qualification, reporting, simulator, and all tests.

The exact baseline command and result were:

```text
PYTHONPATH=src:tests:. .venv/bin/python -m pytest -q
104 passed in 2.884s
```

The installed llama-benchy distribution and executable both reported 0.4.0.
Its `BenchmarkRun` model exposes `context_size`, `prompt_size`,
`response_size`, `is_context_prefill_phase`, `ttfr`, `est_ppt`, and
`e2e_ttft`. It does not expose cache-hit-token or total-request-latency fields.
The runner implements prefix caching as a context-prefill row followed by a
non-prefill row at the same context depth.

## Confirmed gaps

1. Cached workloads required direct cache-token names absent from the actual
   0.4.0 report and could fail despite a valid two-row protocol.
2. `ttfr` was labeled `ttft_ms`; `est_ppt` was not modeled explicitly.
3. The configured memory-boundary sentinel received a hard-coded `false`.
4. “New incumbent” was decided before scoring and conflated with an incumbent
   child.
5. Resume verified tokenizer files but not libraries, exact token IDs, decoded
   output, special-token behavior, metadata, or loading options.
6. Snapshot population wrote directly into a reusable final-directory model
   without a complete atomic manifest/marker protocol.
7. Execution telemetry columns existed but the completion path did not persist
   all before/after/peak summaries or explicit correctness/failure reason.
8. `randomization_block` existed without a durable randomized schedule;
   confirmation ran candidate repetitions in batches rather than interleaving.
9. Stress counted a near-full call that returned without raising even when the
   request result was unsuccessful, and the final gate did not independently
   require the configured successful near-full count.
10. Status, reports, doctor, and simulator did not expose or prove these
    distinctions.

## Architecture decision

The existing progressive campaign architecture remains intact. SQLite schema
v6 adds evidence around the current tables rather than replacing them:

- explicit metric schema/parser/source fields and semantically named latency
  columns;
- complete execution correctness, contamination, token, resource, and artifact
  fields;
- cache-protocol and direct-evidence records;
- persistent phase schedules;
- sentinel events;
- tokenizer resume verifications;
- per-cycle stress results.

Migration is transactional, idempotent, and preceded by SQLite backup. Raw
artifacts and legacy columns remain. An old ambiguous latency value is copied
to `ttfr_ms` only when persisted source metadata proves the original field was
`ttfr`; otherwise it remains ambiguous. Legacy cache evidence is tagged, not
invented. Legacy stress runs receive no fabricated successful cycles.

## Implemented behavior

- A llama-benchy 0.4.0 prefill/follow-up pair is validated by actual row
  fields, case identity, depth, lengths, completion, ordering-independent
  pairing, and reset/truncation checks.
- `protocol` accepts valid inferred reuse without direct hit counts;
  `server_metrics`, `server_logs`, and `strict_direct` require their configured
  direct source.
- Metric schema v3 stores TTFR, estimated prompt processing, E2E-TTFT, and
  total latency separately. Missing total latency remains null.
- Memory-boundary decisions consume measured RAM/VRAM headroom summaries.
- A new-incumbent sentinel is scheduled only after current-fidelity scoring;
  failure prunes the provisional incumbent and prevents promotion.
- Tokenizer snapshots use a unique temporary directory, verification,
  snapshot manifest/completion marker, fsync, and atomic rename. Resume is
  offline and compares file hashes, libraries, loading behavior, self-test
  token IDs/decoded output/special tokens, and metadata.
- Every benchmark execution starts its telemetry sampler before the request,
  stops it afterward, keeps raw samples, writes null-safe summaries, and
  explicitly persists correctness.
- A seeded schedule is stored before execution. Resume returns stale `running`
  positions to `pending`, leaves completed positions untouched, and prevents
  duplicates. Confirmation is blocked and interleaved with a baseline anchor.
- Near-full stress tracks attempted, request-success, correctness,
  qualification, and completed-success counts independently. The configured
  successful count is a hard export/qualification gate.
- Status and reports distinguish measured, calculated, inferred, and
  unavailable evidence. `inspect-benchmark-client` reports executable/package
  identity, help fingerprint, arguments, report fields, cache capability,
  direct evidence, and latency metrics.

## Host boundary

This workspace has no Docker executable, `/dev/kfd`, `/dev/dri`, target image,
GGUF, chat template, or target tokenizer download. It cannot truthfully perform
the requested real Docker smoke, real cached-prefix request, or hardware
promotion demonstration. No container, GPU process, model, driver, clock,
power limit, or unrelated service was modified. The controlled target-host
procedure is in `docs/RUNBOOK.md`.
