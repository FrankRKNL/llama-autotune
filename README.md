# llama-autotune

`llama-autotune` is a safety-first, capability-aware benchmark orchestrator for
real `llama-server` instances. Each executed candidate runs in its own
Docker container, is measured through the OpenAI-compatible endpoint with
`llama-benchy`, and is persisted to SQLite with raw artifacts.

The initial study profile enforces deterministic immutable rules:

- every eligible server uses `--ctx-size 262144`;
- every eligible server uses `--parallel 1`;
- every `llama-benchy` invocation uses `--concurrency 1`.
- cross-request slot matching, prompt-cache RAM, and context checkpoints are
  disabled when the exact server advertises those controls;
- automatic fitting and idle sleeping are disabled when supported.

Short, medium, long, and near-full prompts are workloads inside that fixed
server capacity. A low-fidelity trial may be cheaper, but it may not reduce
capacity, change the model, or introduce concurrent requests.

## What is implemented

- host, CPU, GPU, Docker, image, llama.cpp, and GGUF discovery;
- exact runtime flag parsing from the configured image;
- typed conditional parameters and hard policy validation;
- topology-aware baseline and structural candidate generation;
- adaptive ordered search with confirmation and outward probing;
- historical warm-starting guarded by exact environment compatibility;
- smoke, quick, standard, deep, confirmation, and stress phases in one campaign;
- exact-compatible duplicate and deterministic-failure reuse;
- individual benchmark-sample persistence and cumulative repetition promotion;
- llama-benchy 0.4.0 context-prefill/follow-up cache-protocol verification;
- explicit TTFR, estimated prompt-processing, E2E-TTFT, and total-latency semantics;
- deterministic persisted schedules and interleaved confirmation blocks;
- cheap-first sequential racing with expensive zero-weight sentinels deferred until survivors;
- strategic GPU-topology branch seeding with durable failed-branch evidence reuse;
- UUID-based HIP/HSA runtime-index to physical ROCm telemetry-card mapping;
- fresh per-trial drift anchors that can never be satisfied by historical rows;
- post-score incumbent and measured memory-boundary long-context sentinels;
- per-execution correctness plus raw and summarized resource telemetry;
- fail-closed invalidation of incorrect, excluded, and GPU-contaminated evidence;
- six fidelity levels with strategic long-context sentinels and qualification gates;
- calculated near-full targets using tokenizer/template overhead and output reserve;
- immutable local tokenizer snapshots for network-free timed optimization;
- unique loopback ports, ownership labels, signal-safe cleanup, and VRAM-release checks;
- a single-writer study lock, orphan-container recovery, and crash-window replay;
- endpoint readiness, `/v1/models`, `/slots`, context, alias, and one-slot verification;
- pinned external `llama-benchy` invocation with JSON and progress JSONL capture;
- labelled bounded stdout/stderr capture for failed benchmark subprocesses;
- project-owned protocol/correctness sentinel;
- thinking-disabled streaming content probes with bounded `/no_think` fallback
  and redacted reasoning/content diagnostics;
- ROCm/NVIDIA/host telemetry sampling;
- durable SQLite studies and append-only JSONL trial events;
- configurable phase wall-clock, active-time, cost, trial, and candidate budgets;
- sustained multi-restart stress validation with resource-growth analysis;
- adaptive normalized-simplex refinement beyond fixed tensor-split seeds;
- explicit experimental through production-qualified profile states;
- robust statistics, confidence-aware comparisons, scoring, reports, and exports;
- deterministic synthetic simulator for optimizer testing;
- standard-library test suite and fake OpenAI-compatible server.

Optional Optuna integration is deliberately an adapter, not a requirement. The
deterministic built-in racing optimizer remains usable on air-gapped hosts.
The optimizer trade study and selection rationale are in
[`docs/OPTIMIZER.md`](docs/OPTIMIZER.md).

## Fixed production GPU topology (post28+)

When the production GPU pair is already known, `[gpu_topology] policy = "fixed"`
turns that membership into a hard constraint while leaving useful runtime tuning active.
The optimizer can still explore split mode, asymmetric tensor split, logical main GPU,
MTP draft placement, batch/ubatch, KV cache and the remaining capability-derived knobs,
but it cannot add/remove GPUs. Optional physical GPU IDs fail closed if HIP runtime
indices ever point at different cards. See [`docs/gpu-topology.md`](docs/gpu-topology.md)
and `examples/qwen36-rocmfpx-fixed-2gpu.toml`.

## Quick start

For a release installation, follow [`INSTALL.md`](INSTALL.md). The bundled
`install.sh` creates a new isolated runtime and never starts or resumes a study.

```bash
cd llama-autotune-0.2.2.post45
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[bench]"

llama-autotune doctor --config examples/qwen36-rocmfpx.toml
llama-autotune inspect-benchmark-client \
  --config examples/qwen36-rocmfpx.toml
llama-autotune discover --config examples/qwen36-rocmfpx.toml
llama-autotune inspect-image --config examples/qwen36-rocmfpx.toml
llama-autotune inspect-model --config examples/qwen36-rocmfpx.toml
llama-autotune create-study \
  --config examples/qwen36-rocmfpx.toml \
  --study-dir studies/qwen36-rocmfpx-256k-single
llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase smoke
llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase quick
llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase deep
llama-autotune report --study-dir studies/qwen36-rocmfpx-256k-single
llama-autotune export --study-dir studies/qwen36-rocmfpx-256k-single
```

Run the tests after installing the development dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m llama_autotune simulate --trials 120 --seed 42
```

`optimize` performs real, expensive inference and requires Docker, the
configured image/model, and `llama-benchy`. Use `--dry-run` to inspect proposed
commands without starting containers. Study creation refuses an empty or
semantically mismatched `llama-benchy` version requirement. Discovery records
package metadata, executable identity, help fingerprint, installation path,
and flags, so an upgrade cannot silently change the evidence base.

## Progressive campaigns

Every phase writes to the same `study.sqlite3` and restores the same
`optimizer-state.json`. Quick evidence is therefore not exported and reimported:
deep sees all compatible successes, failures, memory boundaries, uncertainty,
ordered-search brackets, Pareto candidates, pending promotions, and duplicate
fingerprints automatically. A phase ceiling prevents quick from consuming
near-full work; deep selectively promotes only candidates that survived lower
fidelities.

An exact compatible result is not re-executed unless its proposal is an explicit
anchor or confirmation. Repetition targets are cumulative: if fidelity 0 has
one compatible sample and fidelity 1 requires two, promotion adds one sample.
Promotion from three to seven adds four. Every sample retains its own raw
artifact and phase/fidelity provenance; outlier filtering never deletes it.
Only missing compatible repetition indices or workloads are run.

Composite scores are derived evidence, not replacements for those raw samples.
Each scored trial records its scoring-protocol identity. On resume, a compatible
study with an older protocol is rescored against its effective baseline and the
persisted optimizer evidence is refreshed without rerunning completed workloads.
This migration is idempotent and leaves raw execution artifacts unchanged.
Configuration and environment fingerprints, rather than the package version
alone, continue to decide whether evidence may be pooled.

Material environment drift is rejected on resume; cross-study evidence is
classified as fully compatible, compatible after confirmation, historical prior
only, or incompatible.

Fidelity 0 intentionally uses cheap 1K and optional 4K prompts. A configurable
sentinel runs 65K strategically for the baseline, new branches, cadence, new
incumbents, memory boundaries, and pre-promotion. Later fidelities retain
representative 65K/128K work. The fidelity-4 near-full gate derives its target
from the exact locally snapshotted tokenizer, active chat template, generation
reserve, special tokens, utilization, and safety margin. A 200K prompt cannot
qualify.

Discovery resolves a Hugging Face tag or branch to an immutable commit,
snapshots and hashes tokenizer files, and performs a deterministic offline load
and tokenization self-test. Timed optimization passes the local directory to
benchy and makes no Hugging Face request. Qualification fails before server
launch if this snapshot is missing or changed. Resume rechecks the atomic
snapshot marker, every file hash, loading options, relevant library versions,
exact token IDs, decoded output, special-token behavior, and tokenizer metadata.
A library change with identical behavior is `requires confirmation`; changed
token IDs are incompatible.

llama-benchy 0.4.0 represents cached-prefix work as two rows: a
`is_context_prefill_phase=true` context load and a non-prefill follow-up at the
same `context_size`. A structurally valid pair is necessary but is no longer
treated as proof that llama.cpp reused the prefix. Runtime evidence classifies
the result as `confirmed`, `inferred`, `unconfirmed`, `fallback`, or
`protocol_failure`; an explicit full-reprocessing server message overrides all
positive protocol inference. Only `confirmed` and strongly `inferred` rows are
valid cache-specific scoring evidence. A completed fallback may be retained as
separately labelled ordinary full-context evidence, never as a cache hit.

Cost reporting separates logical evidence volume from physical protocol work.
Cached-prefix admission includes the mandatory prefix-prefill leg and reserves
full follow-up reprocessing while the cache outcome is unknown. Reused evidence
costs zero new physical work; avoided cost is reported separately rather than
subtracted from consumption twice. Physical admission also resolves and charges
the llama-benchy 0.4.0 calibration, coherence, generation-latency, discarded
main-warmup, and bounded content-probe/retry legs. Exact chat-template prompt
counts are required; an incomplete protocol contract fails closed rather than
using guessed overhead constants. See `docs/DESIGN.md` for the formulas.

Latency objectives are explicit under `[objectives.latency]`. `ttfr` is stored
as `ttfr_ms`, `est_ppt` as `estimated_prompt_processing_ms`, and `e2e_ttft` as
`e2e_ttft_ms`. None is renamed to total request latency; that field remains null
unless directly measured or derived from valid timestamps.

### POST42 study reconciliation and budget extensions

Reconcile an existing study on a copy before resuming expensive work:

```bash
llama-autotune reconcile-study \
  --study-dir /path/to/existing-study \
  --output-copy /path/to/post42-acceptance-copy
```

Reconciliation preserves raw trial/workload rows and appends versioned cache,
physical-cost, qualification, and promotion interpretations. Re-running it with
the same source state is idempotent. If the corrected physical planner proves a
phase or study budget is structurally too small, extend it without rewriting the
original study TOML/fingerprint:

```bash
llama-autotune extend-budget \
  --study-dir /path/to/study \
  --scope phase --phase deep --amount 400 \
  --reason "fund corrected atomic F3/F4 comparison reserve"
```

Use `doctor --study-dir ...` after reconciliation/extension to inspect the latest
comparison-feasibility snapshot before `resume`.

Each phase persists a seeded execution schedule before measuring. Workload
order is randomized inside repetition blocks, completed positions are not
rerun, and confirmation alternates the baseline anchor and finalists rather
than measuring all baseline repetitions first.

`status` reports both active runtime and normalized cost. `watch` renders the
same lifecycle as a compact terminal dashboard and adds current workload,
container health, and recent server timing lines. It deliberately distinguishes
attempted trials from all SQLite trial records, so infeasible search proposals
do not make a `24`-trial budget appear exceeded. The configured F0 evidence plan defines the legacy logical 1.0-unit
normalizer. POST42 admission uses *physical-compute* units against that same
denominator, so a real F0 reservation can exceed 1.0 when mandatory protocol
legs, correctness probes, or retries must run. Later fidelities scale from the
resolved physical request plan while keeping the server at 262,144 tokens and
one slot. Budgets are maximums, not promised runtimes: convergence or completed
qualification can stop a phase early.

For a detached run:

```bash
nohup .venv/bin/llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase deep \
  > optimize.log 2>&1 < /dev/null &
echo $! > optimize.pid
```

Follow it without an external `watch`, `jq`, or `sqlite3` installation:

```bash
.venv/bin/llama-autotune watch \
  --study-dir studies/qwen36-rocmfpx-256k-single
```

After a reboot, use `resume`; it reads the active phase from SQLite, rejects a
materially changed environment, reconciles incomplete rows, and removes only
orphan containers whose exact ID and ownership labels match this study.
An orderly interrupt returns the active trial to a resumable proposal: completed
sample executions stay reusable, while only an in-flight sample is marked
interrupted and scheduled again. Resume continues with the same trial identity
instead of double-counting or discarding clean evidence.
When the recorded active phase is already completed, post11 selects the next
enabled phase instead of reopening it.

If the process and owned containers are gone but SQLite still says `running`,
inspect recovery without modifying anything:

```bash
.venv/bin/llama-autotune repair-study \
  --study-dir studies/qwen36-rocmfpx-256k-single
```

Mutation requires `--apply`, an exclusive study lock, no managed container, and
an automatic online SQLite backup. Partial-trial samples are retained with an
explicit exclusion marker; they cannot silently become reusable evidence.

## Safety model

Trial containers have no restart policy, bind only to `127.0.0.1`, and mount
models read-only. Cleanup requires both the recorded container ID and all
study/trial ownership labels. The tool never removes containers discovered only
by name. It never kills unrelated processes or changes drivers, clocks, power,
fan policy, BIOS, kernel, or host tuning.

Configuration values are converted to argument arrays. No configuration field
is executed as a shell fragment.

Only one optimizer or cleanup writer can own a study at once. After an
unexpected process death, resume verifies and removes only exactly labeled
orphan containers, registers their recovery evidence, replays committed trial
results, and continues any durable `proposed` row with the same trial ID.
Background load on a selected GPU pauses the study without consuming that
proposal or its normalized budget. Configurable occupancy policies are `fail`,
`wait`, `exclude-busy-gpus`, and explicit `allow-with-warning`. A new unrelated
GPU PID during a trial contaminates the result; unrelated processes are never
killed.

Database schema upgrades are transactional. Before a nontrivial upgrade the
tool writes a SQLite backup beside the study database, maps older trials to the
`legacy` phase, records the schema version, and refuses a destructive downgrade.

## Source-of-truth policy

llama.cpp evolves quickly. The upstream server and multi-GPU documentation are
useful priors, while the exact image's `--version`, `--help`, `--list-devices`,
controlled probes, and endpoint behavior are authoritative for a study:

- <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md>
- <https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md>
- <https://github.com/eugr/llama-benchy>
- <https://optuna.readthedocs.io/>
- <https://automl.github.io/SMAC3/>

No benchmark result is bundled with this repository. Reports only use persisted
executions from the current study.

## Current qualification boundary

The codebase can be fully unit- and integration-tested without GPUs. Production
qualification is intentionally host-specific. Profiles move through
`experimental`, `short-context-qualified`, `long-context-qualified`,
`near-full-qualified`, `confirmation-qualified`, `stress-qualified`, and
`production-qualified`. A winner is not exported until the calculated near-full
gate, repeated confirmation, clean restart reproduction, and configured
sustained stress pass on the target host. Stress independently requires the
configured number of successful near-full cycles; ordinary failure allowances,
restart success, thermals, and memory stability cannot bypass that gate.
Required MTP also
needs persisted proposed/accepted draft-token counters; an enabled flag or slot
marker alone is not enough. Exported production profiles pin the discovered
image digest or immutable image ID. See
[`docs/DESIGN.md`](docs/DESIGN.md), [`docs/OPTIMIZER.md`](docs/OPTIMIZER.md),
and [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

## Adaptive parameter search (post22)

post22 performs persistent coordinate search around durable balanced and Pareto frontiers. Numeric ordered parameters may move between coarse anchors, follow a measured improving direction, bracket a regression, and refine locally. The search is objective-lane aware and includes explicit `batch_size × ubatch_size` and `mtp_draft_tokens × mtp_p_split` interaction probes.

Inspect what was actually measured and what the optimizer is learning with:

```bash
llama-autotune search-status --study-dir /path/to/study
```

`watch` also displays a compact adaptive-learning summary when post22 observations are available.
"# llama-autotune" 
