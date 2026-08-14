# Design

## Decision summary

The optimizer is split into a deterministic safety/lifecycle core and a
replaceable proposal engine. Runtime discovery and policy validation happen
before any proposal reaches Docker. This keeps a model-based optimizer from
turning unsupported or unsafe values into shell commands.

One study is one campaign. `smoke`, `quick`, `standard`, `deep`,
`confirmation`, and `stress` are durable phase rows in the same database, not
separate optimizer studies. A phase sets a fidelity ceiling and optional trial
cap; it never clears the queue, RNG state, observations, empirical memory
boundary, incumbents, Pareto evidence, or uncertainty model.

The built-in proposal engine uses:

1. immutable production and conservative baselines;
2. topology-aware structural branch seeds;
3. conditional randomized exploration;
4. successive fidelity promotion with confidence bounds;
5. ordered one-dimensional bracket/refinement searches inside active branches;
6. local mutation around several diverse incumbents;
7. periodic anchor candidates;
8. persisted randomized workload blocks and interleaved finalist confirmation;
9. post-score long-context validation for an apparent new incumbent.

Optuna can supply ask/tell proposals when installed. SMAC3 was evaluated but is
not a runtime dependency. The runtime, evidence, and promotion rules remain
project-owned. See [`OPTIMIZER.md`](OPTIMIZER.md) for the comparison and
selection rationale.

## Trust boundaries

```mermaid
flowchart TD
    C["Validated study config"] --> D["Runtime discovery"]
    D --> S["Conditional search space"]
    S --> P["Policy + feasibility gate"]
    P --> R["Docker trial runner"]
    R --> V["Endpoint verification"]
    V --> B["llama-benchy + sentinel"]
    B --> E["SQLite + raw evidence"]
    E --> O["Promotion / next proposal"]
    O --> P
```

- Configuration is data, never shell.
- GGUF metadata is parsed as untrusted binary data with length limits.
- Docker ownership requires an exact ID plus three labels.
- Trial endpoint exposure defaults to loopback.
- Results without complete policy verification are ineligible.

## Runtime capability registry

Every study archives:

- image ID and repo digests;
- server version, help, device list, binary SHA-256, and linked libraries;
- parsed long flags, aliases, enum values, and defaults;
- controlled probe outcomes;
- llama-benchy version/help and supported output switches.

Static knowledge is a prior only. If the help parser and a controlled invocation
disagree, the controlled probe wins and the discrepancy is recorded.

## Trial state machine

```mermaid
stateDiagram-v2
    [*] --> Proposed
    Proposed --> Rejected: static or policy gate
    Proposed --> Starting: feasible
    Starting --> Verifying: endpoint ready
    Starting --> Failed: timeout, crash, OOM
    Verifying --> Benchmarking: 256K + one slot
    Verifying --> Invalid: wrong model, context, slots
    Benchmarking --> Completed
    Benchmarking --> Failed
    Completed --> Promoted
    Completed --> Pruned
    Failed --> Cleanup
    Invalid --> Cleanup
    Promoted --> Cleanup
    Pruned --> Cleanup
    Cleanup --> [*]
```

Cleanup is a `finally` path and also runs for SIGINT/SIGTERM. An interrupted
study can resume because each transition and terminal classification is
persisted.

## Fidelity

All levels launch the same 262,144-token, one-slot server:

| Level | Cost changes | Mandatory coverage |
|---|---|---|
| F0 | cumulative target 1 | startup, correctness, 1K/optional 4K |
| F1 | cumulative target 2 | short and 8K–16K screening |
| F2 | cumulative target 3 | language, code, structured output, 32K/65K |
| F3 | configured repeats | 65K, 128K, optional 192K |
| F4 | selective promotion | calculated near-full prefill plus generation |
| F5 | repeated finalists | confirmation, clean restarts, sustained stress |

Near-full prompt size is calculated from server tokenization and reserves
generation, measured template/special overhead, target utilization, and a
configured safety margin. Absolute and relative tolerances are applied to that
calculated target; a fixed 200K threshold is not used.

Confirmation and stress use fresh containers, check that GPU memory returns to
the pre-trial envelope, and repeatedly expose one 262,144-token slot. Stress
runs configured short/medium and near-full cycles across clean restarts, samples
steady-state RAM/VRAM/temperature/clocks, analyzes resource-growth slopes, and
persists a dedicated report. Required MTP is qualified only when
persisted timing or server-log counters record both proposed and accepted draft
tokens. A flag or speculative slot marker alone is insufficient.

The near-full stress requirement is an independent gate. A cycle counts as
completed successfully only when the request succeeds, correctness passes, the
calculated prompt target is reached, generation completes, no truncation or
context reset occurs, and contamination policy accepts the sample. Allowed
ordinary request failures never substitute for missing near-full successes.

Long-context sentinels have distinct pre-score and post-score triggers. An
incumbent child is not a new incumbent. The latter exists only after current
fidelity aggregation and objective/tie-breaking. Its incumbent status remains
provisional until a compatible sentinel is reused or a new sentinel passes.
Measured VRAM/system-RAM headroom can independently trigger the sentinel.

Each fidelity has two explicit normalized token ledgers. Logical cost describes
useful workload evidence. Physical protocol cost is the admission/compute model
and uses the fail-closed `physical-protocol-token-cost-v2` contract. For planned
repetitions `R`, reused repetitions `U`, measured main-request cost `M`, discarded
main-warmup count `W`, warmup-request cost `M_w`, resolved per-invocation client
legs `A`, and explicit once-per-workload probe reserve `P`, the formulas are:

```
physical_full     = R       * (M + W * M_w + A) + P
physical_reserved = (R - U) * (M + W * M_w + A) + P
reuse_avoided     = U       * (M_reuse + W * M_w_reuse + A)
```

`P` is not multiplied by repetitions and is not silently treated as avoided;
the caller omits it only when compatible probe evidence is itself reused. For a
standard workload, `M = prompt + generation`. For a cached workload with prefix
`D`, new suffix `N`, and generation budget `G`, confirmed reuse reserves
`M = (D + G) + (N + G)`, while fallback or the default unknown-cache policy adds
another `D` for full follow-up reprocessing. The discarded cache warmup has its
own status and defaults independently to the fallback reserve.

The audited llama-benchy 0.4.0 contract adds its prompt-adaptation calibration
request, a second system-context calibration when a tokenizer is loaded, the
coherence request when enabled, three one-token requests for `generation`
latency mode, and one discarded duplicate of each main benchmark case unless
`--no-warmup` is effective. Prompt adaptation forces the calibration requests
even with `--no-warmup`. `api` latency performs three non-inference GETs, so it
adds no token charge. The content probe reserve contains its primary request and
both exact bounded `/no_think` retry variants (thinking keyword accepted versus
rejected). Both retries are needed in the worst case: an empty primary can cause
the thinking-disabled retry, which can then reject that keyword and cause the
default-template retry. The retry generation maximum is the protocol-defined
`max(primary_generation, 256)`.

All auxiliary prompt counts must be resolved with the effective chat template
or authoritative usage. A missing workload contract is an error: the planner
never inserts model-independent template-overhead constants. Compatible sample
rows from earlier phases are credited, so reused work consumes neither execution
count nor physical cost again; avoided work remains a separate audit quantity
and is never double-subtracted. Observed server token totals reconcile the model
after execution. The study uses this cost budget and active wall-clock time, plus
convergence and explicit interruption; fidelity never changes context capacity.

The integration path is explicit: obtain unresolved client requests from
`BenchyAdapter.protocol_request_sequence(tokenizer_available=...)`, resolve every
key in `required_prompt_token_keys`, resolve optional
`content_probe_request_specs(...)` with both the ordinary and `/no_think` chat
prompt counts, and pass the resulting `BenchmarkProtocolContract` to
`workload_cost_breakdown` (or a workload-name mapping to
`fidelity_cost_breakdown`). The standard-phase scheduler invokes benchy once per
repetition (`runs_override=1`), which is the per-invocation multiplier assumed by
these formulas.

## Persistence

SQLite schema v6 stores studies, trials, workload definitions, individual
executions, derived raw/filtered aggregates, qualification results, tokenizer
manifests, stress runs/samples, phase budgets, and stop events. Large logs and
tool outputs remain content-addressed files referenced from the database. A
material environment-fingerprint change stops automatic resume. The user may
create a new labeled study, but incompatible evidence is never silently pooled.
Optimizer queues, RNG state, empirical OOM boundaries, anchor drift, ordered
search brackets, and observed trial IDs are checkpointed independently. A
proposal is committed to SQLite before execution; resume reconciles SQLite
against an older optimizer checkpoint, reuses pending trial IDs, and replays
each completed result at most once. Artifact registration is path-contained,
symlink-safe, and idempotent.

Legacy aggregates remain preserved and are explicitly tagged when individual
samples cannot be reconstructed. Migration never fabricates executions.

Schema v6 additionally stores `phase_schedules`, `sentinel_events`,
`tokenizer_resume_verifications`, and per-cycle stress evidence. Execution rows
persist correctness and failure reason, contamination, requested/actual token
counts, explicit metric-schema/source metadata, before/after/peak RAM and
per-GPU VRAM/temperature/clocks, utilization/power summaries, and paths to raw
benchmark, telemetry, and server-log artifacts. Null means unavailable.

llama-benchy 0.4.0 cached-prefix evidence is modeled as protocol requested,
prefill/follow-up observed, depth/length match, protocol completed, runtime
telemetry available, and a derived status: confirmed, strongly inferred,
unconfirmed, fallback/full reprocessing, or protocol failure. Structural
protocol completion alone is unconfirmed. Explicit server fallback has highest
precedence. Only confirmed or strongly inferred rows satisfy cache-specific
scoring semantics; completed fallback rows may be relabelled as ordinary
full-context evidence with derived provenance.

Metric schema v3 maps `ttfr`, `est_ppt`, and `e2e_ttft` to distinct fields.
Total request latency is populated only from a direct value or valid timing
boundaries. Legacy ambiguous values remain in their original columns with
parser/source metadata and are not silently reinterpreted.

A non-blocking file lock admits one optimizer or cleanup writer. Resume first
verifies and removes only exact-ID, exactly labeled orphan containers while
retaining inspect/log/cleanup evidence. Background use of a selected GPU pauses
before the trial enters `running`, leaving the same proposal available for
resume. Active runtime is accumulated in SQLite; paused downtime is excluded
and neither the wall-time nor normalized-cost budget resets.

Schema v4 adds phase lineage, effective candidate/configuration fingerprints,
environment/model/binary/image/benchmark fingerprints, promotion state,
suggestion source, optimizer generation, reuse events, and workload source
lineage. A migration backs up the database with SQLite's backup API before
opening one transaction, maps old evidence to `legacy`, records the new schema
version, and refuses a newer-schema downgrade.

Candidate identity is based on the effective normalized configuration, not the
proposal reason. Dictionary order and equivalent tensor ratios such as `1,1`
and `2,2` hash identically; GPU and tensor order remain meaningful. Exact
compatible successes and deterministic failures are reused. Startup/network
timeouts and external GPU interference remain retryable. A higher-fidelity
promotion queries workload evidence independently and skips only measurements
whose environment, benchmark definition, and repetition count are sufficient.
The report records both planned and actually consumed normalized cost.

## Compatibility policy

Evidence is classified as:

| Class | Use |
|---|---|
| Fully compatible | Direct duplicate/workload reuse |
| Compatible after confirmation | Prior plus scheduled revalidation |
| Historical prior only | Proposal seed; old objective is not a current measurement |
| Incompatible | Archived only; excluded from comparison |

Material changes include the GGUF, tokenizer, chat template, image, server
binary, llama.cpp/ROCm identity, GPU ordering, benchmark client, workloads,
scoring contract, or immutable 256K/one-slot/one-request rules.

## Statistics

Ranking uses workload-level medians, MAD, bootstrap confidence intervals,
paired differences when seeds align, and a configurable practical-effect
threshold. A candidate is pruned only if its optimistic bound is practically
worse than an incumbent's pessimistic bound. Near ties prefer reliability,
near-full qualification, memory headroom, latency, energy, simplicity, and
lower variance in that order.
