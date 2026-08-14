# Quick-study forensic audit: 2026-08-11 adaptive campaign

## Scope and conclusion

This document reconstructs the captured study
`qwen36-rocmfpx-post22-adaptive-full-20260811` from the supplied
`llama-autotune-results-quick` directory and the implementation that produced
it. It is an incident report for the pre-remediation behavior; a later source
tree can contain fixes for the paths named below.

The study does **not** establish a winning configuration. Its raw benchmark
rows remain useful, but every successful trial was persisted with a composite
score of exactly `1.0` because no executed row was recognized as the baseline.
Most alternatives were measured once at fidelity 0, there was no confirmation
campaign for them, and the run ended during trial 25. Any score recalculated in
this report is diagnostic only: it demonstrates that the raw measurements were
not flat, not that the largest observed value is reproducible or deployable.

The two release-blocking findings are:

1. a branch seed that was operationally equivalent to the configured baseline
   ran first, but baseline lookup required `proposal_reason == "baseline"`;
   the scorer therefore compared every candidate with itself and collapsed all
   stored scores and confidence intervals to `1.0`;
2. a clean user interrupt terminalized trial 25 while leaving its active
   workload execution `running`, which prevents exact sample-boundary resume
   even though the container and port were cleaned up correctly.

The run also spent 5,555.1 seconds on 24 long-context sentinels because every
scored low-fidelity candidate was treated as a new incumbent. That is 60.5% of
all completed benchmark-execution time in the capture.

## Evidence boundary

The findings above and below are based on these captured sources:

- `study.sqlite3`, including studies, phases, trials, workload executions,
  persistent schedules, sentinel events, and events;
- `study.toml`, `optimizer-state.json`, `adaptive-search.json`,
  `adaptive-frontier-recovery.json`, and `optimizer-queue-priority.json`;
- per-trial candidate, benchmark, telemetry, server-log, correctness, and
  cleanup artifacts;
- the pre-remediation paths in `study.py`, `analysis/scoring.py`,
  `optimizer/racing.py`, `optimizer/ordered_search.py`, `progress.py`, and
  `cli.py`.

The database and raw artifacts should be treated as immutable evidence.
Repairing derived scores or optimizer state should use a backup and an
auditable migration; it should not rewrite benchmark output, execution timing,
correctness, or telemetry.

All timestamps in this report are UTC, as stored by the study.

The supplied capture contains no source-tree fingerprint or declared source
revision for the pre-remediation optimizer. Its exact original source revision
therefore cannot be established from the artifacts alone; code-path attribution
in this report is to the supplied source snapshot. Post-remediation create and
resume paths persist the application version, aggregate source-tree fingerprint,
and a per-file hash manifest so future migrations identify their exact code.

## Evidence snapshot at interruption

| Item | Captured value |
| --- | --- |
| Study status | `paused` |
| Study stop reason | `quick: interrupted by user` |
| Study creation | 2026-08-11 16:21:15 |
| Last update | 2026-08-11 19:33:12 |
| Smoke phase | completed after its one-trial limit |
| Quick phase | paused during its 24th trial row |
| Trial rows | 25 total: 21 `completed`, 3 `promoted`, 1 `externally_interrupted` |
| Successful/scored trial rows | 24, all stored as `1.0` |
| Stored balanced confidence intervals | all `[1.0, 1.0]` |
| Rows with `proposal_reason = baseline` | 0 |
| Qualified trial rows | 0 |
| Workload executions | 77 `completed`, 1 `running` |
| Completed execution quality | 77/77 correctness-passed, clean, and not excluded |
| Persistent schedule rows | 56 `completed`, 1 `skipped` |
| Observed trial error classes | one `KeyboardInterrupt`; no other error class |
| Optimizer queue at capture | 101 candidates with 6 exact duplicate groups / 12 entries |

The active-runtime counter was 9,781.6 seconds. Completed benchmark executions
account for 9,182.8 seconds; the difference includes startup, health checks,
content probes, scoring, cleanup, and other orchestration work.

## Chronological reconstruction

### Phase-level timeline

| Time | Event |
| --- | --- |
| 16:21:15 | Study created with the two-GPU tensor baseline and quick early-stop settings `minimum_trials=24`, `patience_trials=20`, `minimum_relative_improvement=0.005`. |
| 16:22:30 | Smoke phase started. Its budget allowed one trial. |
| 16:22:31–16:28:59 | Trial 1 ran as `branch_seed`, fidelity 0. Its effective configuration was the normalized baseline. It completed short-chat, small-chat, and the first-candidate-in-branch sentinel, then was promoted. |
| 16:28:59 | Smoke stopped because the phase trial budget was reached. The literal `baseline` proposal remained queued. |
| 16:56:39 | Quick phase started. The capture does not establish the cause of the 27-minute gap, so none is inferred here. |
| 16:56:39–17:10:15 | Trial 2 promoted trial 1 to fidelity 1. It ran the same effective configuration, adding normal-chat and medium-context evidence, and ran a post-score sentinel labeled `new-incumbent`. |
| 17:10:15–18:26:57 | Trials 3–14 tested one-parameter batch, MTP, threading, draft-cache, draft-device, and draft-offload changes at fidelity 0. |
| 18:26:57–18:46:18 | Trials 15–17 tested three two-parameter interactions at fidelity 0. |
| 18:46:18–19:31:40 | Trials 18–24 tested batch-thread, polling, priority, and MTP-minimum settings at fidelity 0. |
| 19:31:40 | Trial 25 began with `mtp_p_min=0.375`. |
| 19:31:49–19:32:48 | Trial 25 execution 77, small-chat repetition 0, completed cleanly. Schedule row 56 also completed. |
| 19:32:48 | Trial 25 execution 78, short-chat repetition 0, started. |
| 19:33:12 | A user interrupt reached the outer trial handler. Trial 25 became `externally_interrupted`; schedule row 57 became `skipped`; execution 78 remained `running`. |
| 19:33:12 | `cleanup.json` recorded `container_removed=true`, `port_released=true`, no cleanup error, and `state=cleanup-complete`. The study and quick phase were paused. |

### Tested configuration matrix

The configured baseline used batch 4096, ubatch 256, 12/12 threads,
`mtp_draft_tokens=6`, `mtp_p_split=0.1`, poll 50/1, tensor mode over GPUs 0 and
1, and tensor weights `[1.0, 1.0]`. Normalization stored the effective tensor
weights as `[0.5, 0.5]` and added derived device-selection fields. “Change”
below is relative to that effective normalized configuration.

The diagnostic score column is an offline, approximate recomposition against
trial 2's effective-baseline metrics, rounded to four decimals. For fidelity-0
rows it uses the common score-bearing short-chat and small-chat observations;
the sentinel is a gate and has no objective weight. The values were not stored
by the captured run, have no meaningful one-sample confidence interval, and
must not be read as a ranking.

| Trial | Phase / fidelity | Proposal | Change from effective baseline | Terminal status | Stored score | Diagnostic only |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 1 | smoke / F0 | branch seed | none; effective baseline | promoted | 1.0000 | ~1.0107 |
| 2 | quick / F1 | promotion | none; effective baseline and diagnostic reference | promoted | 1.0000 | 1.0000 |
| 3 | quick / F0 | adaptive refinement | `batch_size=2048` | promoted | 1.0000 | ~1.0264 |
| 4 | quick / F0 | adaptive refinement | `batch_size=6144` | completed | 1.0000 | ~1.0248 |
| 5 | quick / F0 | adaptive refinement | `ubatch_size=384` | completed | 1.0000 | ~1.0518 |
| 6 | quick / F0 | adaptive refinement | `mtp_draft_tokens=3` | completed | 1.0000 | ~0.9909 |
| 7 | quick / F0 | adaptive refinement | `mtp_draft_tokens=9` | completed | 1.0000 | ~1.0264 |
| 8 | quick / F0 | adaptive refinement | `mtp_p_split=0.05` | completed | 1.0000 | ~1.0560 |
| 9 | quick / F0 | adaptive refinement | `mtp_p_split=0.15` | completed | 1.0000 | ~1.0386 |
| 10 | quick / F0 | adaptive refinement | `threads=6` | completed | 1.0000 | ~1.0223 |
| 11 | quick / F0 | adaptive refinement | `mtp_draft_cache_type_k=f32` | completed | 1.0000 | ~1.0193 |
| 12 | quick / F0 | adaptive refinement | `mtp_draft_cache_type_v=f32` | completed | 1.0000 | ~0.9914 |
| 13 | quick / F0 | adaptive refinement | `mtp_draft_device=ROCm1` | completed | 1.0000 | ~1.0253 |
| 14 | quick / F0 | adaptive refinement | `mtp_draft_gpu_layers=0` | completed | 1.0000 | ~1.0250 |
| 15 | quick / F0 | adaptive interaction | `batch_size=6144`, `ubatch_size=384` | completed | 1.0000 | ~1.0492 |
| 16 | quick / F0 | adaptive interaction | `mtp_draft_tokens=9`, `mtp_p_split=0.15` | completed | 1.0000 | ~1.0236 |
| 17 | quick / F0 | adaptive interaction | `mtp_draft_tokens=9`, `mtp_p_min=1` | completed | 1.0000 | ~1.0400 |
| 18 | quick / F0 | adaptive refinement | `threads_batch=6` | completed | 1.0000 | ~1.0443 |
| 19 | quick / F0 | adaptive refinement | `poll=25` | completed | 1.0000 | ~0.9932 |
| 20 | quick / F0 | adaptive refinement | `poll=75` | completed | 1.0000 | ~1.0079 |
| 21 | quick / F0 | adaptive refinement | `prio=-1` | completed | 1.0000 | ~0.7864 |
| 22 | quick / F0 | adaptive refinement | `prio=1` | completed | 1.0000 | ~1.0072 |
| 23 | quick / F0 | adaptive refinement | `prio_batch=1` | completed | 1.0000 | ~0.7626 |
| 24 | quick / F0 | adaptive refinement | `mtp_min_tokens=1` | completed | 1.0000 | ~0.9603 |
| 25 | quick / F0 | adaptive refinement | `mtp_p_min=0.375` | externally interrupted | null | not computable |

Trial 1's ~1.0107 relative to trial 2 is especially useful as a warning: it is
the same effective configuration measured at a different time/fidelity, yet a
single-run comparison appears to move by about one percent. That magnitude is
already as large as the configured practical-improvement threshold.

No two completed alternative configurations were accidental duplicates. The
same effective baseline at trials 1 and 2 was an intentional cross-fidelity
promotion. Duplicate expansion is present in the *pending queue*, not in the
set of completed alternatives.

## Prioritized findings

### P0 — baseline identity failure invalidated every persisted objective score

`RacingOptimizer._initial_candidates()` created a literal baseline proposal,
but queue priority placed branch seeds ahead of it. Because smoke had a
one-trial cap, trial 1 ran as a branch seed and smoke ended with the literal
baseline still pending. Normalization made trial 1 operationally equivalent to
the declared two-GPU tensor baseline, and trial 2 promoted that same effective
candidate, but neither row had `proposal_reason == "baseline"`.

`StudyRunner._baseline_metrics()` selected only successful rows whose proposal
reason was exactly `baseline`. It therefore returned no baseline. The scoring
path then normalized the candidate metrics against the same candidate metrics.
The consequences are visible directly in SQLite:

- all 24 successful rows have `score = 1.0`;
- every stored workload component is `1.0`;
- every correctness, memory, stability, and thermal factor is `1.0`;
- every balanced bootstrap interval is `[1.0, 1.0]`;
- the optimizer received no throughput or latency discrimination.

This was not a genuinely flat hardware response. The raw objective summaries
and offline diagnostic recomposition vary materially. The defect is identity
and fallback logic, not a lack of measurable variation.

Required invariant: an effective baseline must be resolved by normalized
configuration identity and compatible environment/fidelity, not only a
proposal label. The exact baseline must run before any non-baseline score can
be persisted. A non-baseline candidate with no compatible baseline should fail
closed; silently self-normalizing is scientifically invalid.

Derived-score repair should version the score protocol, recompute all
successful rows from unchanged raw executions, and rebuild optimizer evidence
from the repaired outcomes. Merely updating the UI or confidence interval
would leave the stale all-one utility landscape in the optimizer.

### P0 — interrupt handling lost resumable trial state

The active sample path catches `Exception`, while `KeyboardInterrupt` derives
from `BaseException`. The interrupt therefore escaped sample finalization. The
outer trial handler created an `externally_interrupted` outcome, performed a
successful cleanup, and finalized the trial. Trial finalization skipped the
running schedule, but it did not terminalize or re-arm the running workload
execution.

The resulting states disagree:

| Record | Captured state |
| --- | --- |
| Trial 25 | `externally_interrupted`, ended 19:33:12 |
| Execution 77 / small-chat | `completed`, reusable |
| Schedule 56 / small-chat | `completed` |
| Execution 78 / short-chat | `running`, no `completed_at` |
| Schedule 57 / short-chat | `skipped` |
| Container / port cleanup | complete and clean |

Startup reconciliation can mark execution 78 interrupted, but trial 25 is
already terminal and its candidate is already in optimizer `seen`. That does
not resume the trial or reuse its completed sample as intended.

A clean user interrupt should commit a single sample-boundary pause
transaction: retain execution 77 and schedule 56 as completed, mark the active
partial execution non-reusable/interrupted, return its schedule position to
pending, return the trial to proposed/resumable state, and record an event. On
resume, only the missing short-chat sample should run. Cleanup failure is a
separate safety condition and must be recorded without masking the original
interrupt or primary execution failure.

### P1 — new-incumbent detection forced a long sentinel after nearly every trial

The post-score sentinel path looked for prior scores only on rows with
`qualified == true`. Low-fidelity trials are not qualified by design, so the
prior-score list remained empty at fidelity 0. Each new scored F0 candidate was
therefore classified as an apparent new incumbent, irrespective of its score
or the configured one-percent practical-improvement threshold.

All 24 successful trials ran a long-context sentinel:

- 1 for `first-candidate-in-branch`;
- 2 for the configured completed-trial cadence;
- 21 for `new-incumbent`.

The new-incumbent check must compare against successful, scored,
non-diagnostic rows at the same fidelity. Qualification is not required for
that comparison. A sentinel-triggering incumbent should also exceed the prior
best by the configured practical margin, not merely tie or improve by machine
epsilon.

### P1 — flat ties produced contradictory and over-aggressive adaptive moves

The all-one scoring defect exposed inconsistent tie semantics in ordered
search. The reporting path's `best_value()` retained the first observed value
on a utility tie. The dynamic proposal path sorted observations by parameter
value and then selected the lowest tied value before extrapolating. Thus the
status view could identify the baseline as best while the proposer acted as if
the smallest observation were best.

The captured adaptive display/proposals included unsupported transitions such
as:

- batch size `4096 -> 256`;
- draft tokens `6 -> 1`;
- p-split `0.1 -> 0`.

For scale-like parameters, additive extrapolation also takes implausibly large
steps. If 4096 and 2048 suggested a downward trend, a log-scaled next step
would be 1024; linear extrapolation followed by bounds can jump directly to
256. Ties should retain the baseline/incumbent consistently and request more
evidence rather than create a directional claim. Batch-like dimensions should
step geometrically or in a declared ordered domain.

### P1 — adaptive and tensor refinement crowded out mandatory controls and branches

At interruption, the queue contained 101 candidates:

| Proposal class | Count |
| --- | ---: |
| Adaptive refinement | 33 |
| Tensor-split refinement | 48 |
| Branch seed | 8 |
| Ordered neighbor | 5 |
| Promotions | 2 |
| Drift anchor | 1 |
| Literal baseline | 1 |
| Conservative baseline control | 1 |
| Defaults control | 1 |
| Diagnostic control | 1 |

Of the tensor-split refinements, 46 were fidelity 0 and 2 were fidelity 1.
Six exact configuration/fidelity groups contained two queued entries each.

`_observe_tensor_split()` treated every successful candidate carrying a tensor
split as another tensor generation, even when the trial changed an unrelated
parameter. It checked completed/seen candidates but not already queued
candidates, repeatedly appending the same neighbors. At the same time, branch
seeds, the literal baseline, and the scheduled drift anchor had lower effective
priority than the growing adaptive work.

Tensor learning should consume only tensor experiments or actual split
changes, and deduplicate against both seen and queued normalized identities.
The literal baseline, due drift anchors, and mandatory branch seeds need
priority gates. Adaptive generation should be bounded so it cannot make the
conditions required for early stopping unreachable.

### P1 — convergence accounting and its display did not describe all stop gates

The displayed `22/20` no-improvement count was not an off-by-one defect:

1. trial 2 was the first quick score and established the stored best of 1.0;
2. trials 3 through 24 supplied 22 subsequent tied scores;
3. only 23 quick trials had completed successfully at that point, below
   `minimum_trials=24`;
4. trial 25 was the 24th quick trial row but was interrupted before it had a
   usable score.

Even after minimum count and patience are met, `_important_branches_unexplored()`
is an additional stop gate. In this capture required split-mode/GPU-subset
coverage remained pending in the starved branch-seed queue. Therefore the
correct interpretation was “patience met; minimum evidence and mandatory
coverage not met,” not “should already have stopped.”

There is a separate source-level risk: `_update_convergence()` can increment
patience for some terminal outcomes with no score. The captured external
interrupt was excluded, so it did not create the observed `22`; however,
infrastructure failures should never consume scientific no-improvement
patience. Only finite, comparable scores from usable outcome classes should
advance convergence.

Status output should expose each gate independently: usable scored trials
versus minimum, no-improvement versus patience, mandatory branches remaining,
drift-anchor state, and budget/time gates. A single `x/y` label is not enough.

### P2 — “learned slices” and objective lanes overstated the evidence

`adaptive-search.json` contained:

- 36 lane/parameter dimension records;
- 48 observation entries across those records;
- 28 dimensions with exactly one observation;
- 56 candidate-to-lane assignments.

One trial can legitimately populate multiple derived slices, so 36 being
greater than the number of trials is not database duplication. Calling all 36
“learned,” however, implies comparisons that mostly do not exist. A one-point
slice is active/observed, not learned or directionally informative.

Frontier recovery started with only trial 1 as an effective point. The same
single candidate was selected as the balanced, generation-throughput,
prompt-throughput, and latency frontier. Recovery then emitted 38 candidate
records. Duplicate suppression caused later knobs to receive different lane
labels, but there was no distinct specialist evidence supporting those lanes.

Specialist lanes should be created only when a candidate is materially and
reproducibly distinct on that objective. Otherwise all early exploration should
remain in a single balanced/unclassified lane with an explicit evidence grade
such as `one_point`, `comparison_ready`, or `confirmed`.

### P2 — the campaign had screening evidence, not selection evidence

Except for the effective baseline promotion, every completed alternative was
fidelity 0. Each F0 candidate had one short-chat sample and one small-chat
sample. The long sentinel was also one sample and is a correctness/memory gate,
not an objective replicate. No alternative received repeated interleaved
measurement, fidelity-1 confirmation, deeper workloads, qualification, or
stress validation.

The content probe provides useful MTP diagnostics but not enough replication
for parameter selection. Examples:

- effective F0 baseline draft tokens 6: 83 accepted of 89 proposed, 93.3%;
- draft tokens 3: 76/80, 95.0%;
- draft tokens 9: 86/96, 89.6%, with higher observed generation throughput;
- p-split 0.05 and 0.15 retained the baseline 83/89 counters in their probes;
- the `mtp_p_min=1` interaction produced zero proposed/accepted/rejected tokens
  and `verified=false`, so it is not evidence for active MTP behavior;
- trial 25's `mtp_p_min=0.375` never completed both scoring workloads.

These observations identify hypotheses to retest. They cannot decide the best
draft-token or p-split value.

## Workload cost and sentinel waste

| Workload | Completed | Incomplete | Completed execution time |
| --- | ---: | ---: | ---: |
| long-context-sentinel | 24 | 0 | 5,555.1 s (1:32:35.1) |
| small-chat | 25 | 0 | 1,751.6 s (0:29:11.6) |
| short-chat | 24 | 1 running | 1,478.3 s (0:24:38.3) |
| normal-chat | 2 | 0 | 204.3 s (0:03:24.3) |
| medium-context | 2 | 0 | 193.5 s (0:03:13.5) |
| **Total** | **77** | **1** | **9,182.8 s (2:33:02.8)** |

Long sentinels consumed 60.5% of completed benchmark time. Their results are
not useless: all 24 passed and they provide memory/correctness evidence for the
tested candidates. The waste is scheduling density. Under the configured
policy, only the first branch candidate, cadence checks, promotion gates, and
genuinely improved incumbents should have needed this workload.

## Failure taxonomy: observed versus unobserved

The supplied prompt asks for robust behavior around OOMs, deterministic
configuration failures, benchmark failures, cleanup failures, and interrupts.
Only the last category occurred in this captured study.

| Category | Captured evidence | Interpretation |
| --- | --- | --- |
| User/external interrupt | Trial 25, `KeyboardInterrupt` | Observed; exposed the sample-boundary resume defect. |
| OOM / memory infeasible | None | Do not claim that OOM handling succeeded or failed in this run. Test synthetically and in controlled validation. |
| Deterministic launch/configuration failure | None | Not exercised by the captured trials. |
| Benchmark/client failure | None | Not exercised; 77 completed execution rows passed correctness. |
| Correctness failure | None | All 77 completed executions have `correctness_passed=1`. |
| GPU contamination | None | All 77 completed executions were recorded `clean`. |
| Cleanup failure | None | Trial 25 cleanup explicitly succeeded. Cleanup precedence remains a source-level test requirement. |
| Accidental duplicate completed alternative | None | Duplication was in the pending queue; the repeated effective baseline was a promotion. |

Absence in this table is not proof of architectural correctness. Regression
tests should inject each failure class and assert terminal status, patience
eligibility, evidence reuse, cleanup diagnostics, and resume behavior.

## Safe interpretation of the raw results

What the evidence supports:

- the benchmark and telemetry pipeline completed 77 clean, correctness-passing
  executions before interruption;
- several configuration changes produced visibly different raw throughput and
  latency observations despite identical persisted scores;
- negative priority settings in trials 21 and 23 are high-priority candidates
  for rejection/retest because their single-run diagnostic results were much
  worse;
- MTP draft-token and p-split settings are worth a controlled, replicated
  comparison;
- the effective baseline passed all of its tested workloads and sentinels.

What the evidence does **not** support:

- a best configuration;
- a statistically significant improvement over baseline;
- a trustworthy ordering of the apparent ~2–6% improvements;
- a conclusion about deeper context, cached-prefix, near-full-context, or
  stress behavior for any alternative;
- a production deployment change;
- a claim that unobserved failure classes are safe.

In particular, trial 8's approximate diagnostic value near 1.056 is a
one-repetition screening observation. It is not a 5.6% established gain.

## Actionable repair and next-study plan

### Before touching the captured study

1. Make a filesystem archive and SQLite online backup. Preserve the supplied
   database, WAL/SHM state, JSON, logs, and raw benchmark files.
2. Version the repaired baseline-relative score protocol. Recompute only
   derived score fields from compatible raw execution evidence and emit a
   migration event; do not mutate raw metrics.
3. Resolve the effective baseline by normalized configuration identity. In
   this capture trials 1 and 2 are the relevant effective-baseline evidence,
   with trial 2 providing the higher-fidelity reference.
4. Rebuild optimizer observations, adaptive dimensions, incumbent state, and
   convergence from the repaired scores. Do not continue from the all-one
   utilities.
5. Rebuild and deduplicate the pending queue from normalized identities.
   Prioritize the literal/effective baseline, due drift anchor, and mandatory
   branch seeds before new adaptive or tensor refinements.
6. Repair trial 25 through an auditable sample-boundary recovery: preserve
   completed execution 77, exclude/finalize partial execution 78, re-arm only
   its missing schedule position, and make the trial resumable. Never fabricate
   a completed short-chat result.

If these repairs are not implemented as explicit, tested migrations, start a
new study and retain this one as read-only forensic evidence.

### Acceptance gates for the implementation

The following tests should pass before another hardware campaign:

- an effective branch seed cannot shadow the baseline; the first non-diagnostic
  score always has a real compatible baseline;
- scoring a non-baseline candidate without a baseline fails closed rather than
  returning all-one components;
- historical derived scores and optimizer state are rebuilt together when the
  score protocol changes;
- ties use the same incumbent-preserving rule in reporting and proposal code;
- scale parameters propose geometric neighbors and do not jump from 4096/2048
  evidence directly to 256;
- a one-observation slice is labeled observed, not learned;
- specialist objective lanes require distinct material evidence;
- unrelated successful trials do not generate tensor-split neighbors, and
  queued identities are deduplicated;
- baseline, drift anchors, controls, and mandatory branch seeds cannot be
  starved by adaptive expansion;
- only finite comparable successful scores advance no-improvement patience;
- minimum trials, patience, branch coverage, anchors, and budgets are reported
  as separate stop gates;
- a clean interrupt after one sample preserves that sample and resumes only the
  missing sample;
- injected OOM, deterministic failure, benchmark failure, contamination,
  cleanup failure, and interrupt paths preserve the primary failure category
  and apply the intended patience/reuse rules.

### Design of the next measurement campaign

1. Run the exact normalized baseline first and assert its baseline identity in
   SQLite before admitting any adaptive score.
2. Measure the baseline repeatedly and interleave fresh baseline anchors. The
   same-configuration trial 1/trial 2 variation shows why a one-percent
   practical threshold needs replicated noise evidence.
3. Treat the current F0 observations only as screening priors. Retest a small,
   diverse set rather than every apparent top score—for example promising
   ubatch/p-split/thread hypotheses plus the baseline and clearly negative
   controls.
4. Use randomized/interleaved repetitions at the same fidelity. Require the
   confidence interval and practical-improvement threshold to clear baseline
   before calling a candidate improved or running an incumbent sentinel.
5. Promote surviving candidates to fidelity 1 and beyond before selection.
   Include the normal, medium, cached, deeper-context, near-full, qualification,
   and stress gates required by the intended deployment.
6. For MTP, report throughput together with proposed/accepted/rejected counters
   and require verified active behavior. A setting with zero observed draft
   proposals cannot support an MTP tuning conclusion.
7. Reserve sentinel budget for first-branch safety, cadence, real incumbent
   changes, and promotion boundaries. Monitor sentinel-time share explicitly.
8. Declare a winner only after replicated, drift-controlled, higher-fidelity
   evidence. Until then, retain the deployed baseline.

## Final disposition

The raw benchmark capture is valuable and should be preserved. The persisted
scores, adaptive directions, lane assignments, convergence narrative, and
terminal state of trial 25 are not safe to resume as-is. Repair the scientific
identity and resume invariants first, rebuild all derived optimizer evidence,
then perform a smaller replicated campaign. No configuration in this capture
should be promoted to production on the basis of the stored or diagnostic
scores alone.
