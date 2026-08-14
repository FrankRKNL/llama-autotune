# Target-host runbook

Run this on the llm-lab host, not on a workstation that merely has the model
path mounted.

## Preflight

1. Stop or isolate unrelated workloads using the GPUs selected for the study.
2. Confirm the Docker image and GGUF paths in the example configuration.
3. Install the validated benchmark extra. The supplied profile pins
   `llama-benchy==0.4.0`; `doctor` and discovery still inspect the installed
   `--version` and complete `--help` output before accepting it.
4. Run `doctor`, `discover`, `inspect-image`, and `inspect-model`. Discovery
   resolves the configured Hugging Face revision to an immutable commit,
   downloads a local tokenizer snapshot, hashes it, and runs its deterministic
   load/tokenization test.
5. Review `discovery.json`; especially SMT siblings, PCI addresses, active GPU
   processes, free VRAM, image digest, server flags, and chat-template policy.
   Confirm `tokenizer.local_snapshot`, `resolved_revision`,
   `manifest_fingerprint`, file hashes, and `self_test.passed=true`.
6. Run `llama-autotune inspect-benchmark-client --config
   examples/qwen36-rocmfpx.toml`. For llama-benchy 0.4.0 expect cache protocol
   support and schema fields `context_size`, `prompt_size`, `response_size`,
   `is_context_prefill_phase`, `ttfr`, `est_ppt`, and `e2e_ttft`. Direct
   cache-token telemetry is normally unavailable.

Copy-paste setup:

```bash
cd llama-autotune
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[bench]"

llama-autotune doctor --config examples/qwen36-rocmfpx.toml
llama-autotune discover \
  --config examples/qwen36-rocmfpx.toml \
  --output discovery-review
llama-autotune inspect-image \
  --config examples/qwen36-rocmfpx.toml \
  --output discovery-review/runtime
llama-autotune inspect-model \
  --config examples/qwen36-rocmfpx.toml \
  --output discovery-review/model.json
```

## First proof

Create the campaign and run its smoke phase. The first trial is the exact
production baseline reproduced without a restart policy:

```bash
llama-autotune create-study \
  --config examples/qwen36-rocmfpx.toml \
  --study-dir studies/qwen36-rocmfpx-256k-single

llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase smoke
```

Confirm:

- endpoint bound only to loopback;
- `/v1/models` contains the expected alias;
- `/slots` contains exactly one object with `n_ctx = 262144`;
- every benchy command contains `--concurrency 1`;
- the server command contains `--slot-prompt-similarity 0.0`, `--cache-ram 0`,
  `--ctx-checkpoints 0`, and `--fit off` when the image advertises them;
- a required-MTP baseline contains `--spec-type draft-mtp` plus the configured
  draft device, layer offload, and draft KV cache values;
- the trial container is gone afterwards;
- GPU memory returns to baseline;
- `study.sqlite3`, raw command/log/JSON, and telemetry exist.
- one successful `workload_executions` row exists for each F0 workload;
- correctness, raw telemetry path, and available before/after/peak resource
  summaries are persisted for every execution;
- repeating or resuming smoke creates no duplicate completed repetition index.

Only then raise the budget. Discovery is the only stage that may contact
Hugging Face; optimization must continue to work with network access disabled.

## Minimal cumulative-promotion proof

Keep the smoke/quick repetition targets at F0=1 and F1=2. Run the baseline
through smoke, then promote it in quick. The quick phase must add exactly one
new execution for each compatible repeated workload:

```bash
llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase quick

sqlite3 studies/qwen36-rocmfpx-256k-single/study.sqlite3 \
  "SELECT candidate_fingerprint, workload_definition_fingerprint,
          COUNT(*) AS compatible_samples, GROUP_CONCAT(repetition_index)
   FROM workload_executions
   WHERE status='completed'
   GROUP BY candidate_fingerprint, workload_definition_fingerprint
   ORDER BY candidate_fingerprint, workload_definition_fingerprint;"
```

For the promoted compatible workload, expect repetition indices `0,1`, not
three executions. Run `resume` once more and verify the count does not change.

## Controlled cached-prefix proof

Run one standard-phase cached workload with the default `protocol` policy.
Its raw benchy JSON must contain one prefill row and one non-prefill row with
matching context depth, new-prompt length, generation length, concurrency one,
and successful metrics. That proves only structural protocol completion. The
row must also contain positive runtime evidence: expected cache-hit tokens,
newly evaluated tokens consistent with only the follow-up suffix, or an
attributable positive server event. Without it, expect
`cache_reuse_status="unconfirmed"` and cache-specific qualification failure.
Any attributable “forcing full prompt re-processing” message must produce
`cache_reuse_status="fallback"`, even if other fields appear positive. A true
hit is `confirmed`; strong suffix-only evidence is `inferred`. The
`strict_direct` policy requires direct hit-token confirmation.

## Progressive quick-to-deep study

The supplied profile defaults to a **maximum** 48-hour campaign budget and
sequential trials. It may stop much earlier after convergence or successful
qualification. Quick, standard, and deep are not independent studies: each
phase restores the same SQLite evidence and optimizer checkpoint. Deep keeps
the quick incumbents, failures, OOM boundaries, ordered brackets, and diverse
promotions; it does not start from an empty sampler.

The profile also has a normalized fidelity-cost budget. `status` shows both
consumed cost and active runtime. A trial already in progress may finish just
past a budget boundary; no new trial starts after the next boundary check.

Continue and monitor:

```bash
llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase quick

llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase standard

llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase deep
```

In a second terminal:

```bash
cd llama-autotune
. .venv/bin/activate
llama-autotune watch \
  --study-dir studies/qwen36-rocmfpx-256k-single
```

Pause and resume:

```bash
llama-autotune pause \
  --study-dir studies/qwen36-rocmfpx-256k-single
llama-autotune resume \
  --study-dir studies/qwen36-rocmfpx-256k-single
```

`resume` reads the active phase from SQLite. It does not rely on a PID file as
proof of liveness. A completed active phase advances to the next enabled phase.
During an ordinary resume it reconciles trials left in `running`, replays
committed results missing from the last optimizer checkpoint, returns an
interrupted schedule entry to `pending`, skips completed positions, reruns the
tokenizer self-test offline, and cleans only exact-ID, exact-label study
containers.

If `watch` says the optimizer is stopped while the database still says
`running`, first inspect the separate stale-lifecycle recovery plan:

```bash
llama-autotune repair-study --study-dir "$STUDY"
```

Apply only after confirming that no real optimizer or managed container remains:

```bash
llama-autotune repair-study --study-dir "$STUDY" --apply
```

This pauses a stale active phase. Add `--close-active-phase` only when the phase
is intentionally accepted as finished. Both apply modes create an online
SQLite backup and preserve raw evidence; samples belonging to an incomplete
trial are marked excluded from reuse.

## Detached nohup execution

After smoke succeeds, a phase can run without an open SSH session:

```bash
cd /home/frank/llama-autotune

STUDY="/home/frank/llama-autotune/studies/qwen36-rocmfpx-256k-single"
LOG="/home/frank/llama-autotune/optimize.log"
PIDFILE="/home/frank/llama-autotune/optimize.pid"

nohup .venv/bin/llama-autotune optimize \
  --study-dir "$STUDY" \
  --phase quick \
  >"$LOG" 2>&1 < /dev/null &
echo $! >"$PIDFILE"

.venv/bin/llama-autotune status --study-dir "$STUDY"
tail -f "$LOG"
```

For deep continuation, run the same command with `--phase deep`; do not create a
new study. After a reboot:

```bash
cd /home/frank/llama-autotune
STUDY="/home/frank/llama-autotune/studies/qwen36-rocmfpx-256k-single"

nohup .venv/bin/llama-autotune resume \
  --study-dir "$STUDY" \
  >> optimize.log 2>&1 < /dev/null &
echo $! > optimize.pid
```

If selected GPUs contain unrelated processes or remain unsafe after cooldown,
the study pauses before consuming the pending trial. Clear the contamination,
inspect `environment-blocked.json`, and use `resume`; the same trial ID is
retained. The presence of `optimize.lock` by itself does not mean a process is
active—the OS lock, not the persistent file, is authoritative.

The default target policy waits up to 60 minutes for selected GPUs. For a
scientifically comparable four-GPU campaign all four target cards should be
free. The tool never kills unrelated PIDs. A new external PID observed after a
trial starts marks the measurement contaminated and preserves its telemetry.

## Finalist validation and report

```bash
llama-autotune validate \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --top 5

llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase confirmation

llama-autotune optimize \
  --study-dir studies/qwen36-rocmfpx-256k-single \
  --phase stress

llama-autotune report \
  --study-dir studies/qwen36-rocmfpx-256k-single

llama-autotune export \
  --study-dir studies/qwen36-rocmfpx-256k-single
```

## Production cutover

Use only an exported profile marked `production-qualified`. Compare its image digest and
model fingerprint again immediately before deployment. Keep the exported
baseline Compose service as the rollback target. A production profile must
include the fidelity-4 calculated near-full gate, prior repeated confirmation,
clean restart evidence, the configured sustained stress pass, memory headroom,
and—when required—observed MTP proposal and acceptance counters. Export pins
the discovered image digest or image ID and refuses mutable-only image
references.

The stress report must show
`near_full_completed_successfully >= required_near_full_cycles` and
`near_full_independent_gate_passed=true`. Restart, thermal, memory, and ordinary
request-failure checks cannot compensate for a missing mandatory near-full
cycle.

Trial containers always use `--restart no` and never overlap on the same GPUs
because the study lock and occupancy checks serialize ownership. Only the final
exported production service may use the configured `unless-stopped` or `always`
restart policy.
