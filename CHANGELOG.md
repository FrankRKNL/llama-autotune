# Changelog

## 0.2.2.post46 — 2026-08-14

- Introduce the redesigned adaptive coarse-to-fine search policy (`optimizer.method = "adaptive"`) as an opt-in backend; `racing` remains the default and is unchanged.
- Add a pure, deterministic, fully serializable search-policy package (`optimizer/adaptive/`) separated from the execution/evidence engine: capability-derived parameter domains, one-dimensional direction/expand/bracket/refine line search, learned-noise adaptive confirmation, and structural branch incumbents with noise-aware domination plus Pareto-specialist preservation.
- Replace fixed repetition counts with a noise-driven confirmation policy: large gaps are accepted with minimal repeats, marginal gaps earn confirmation runs, ties are treated as equivalent.
- Learn OOM boundaries for resource-monotone parameters and shrink the domain safely instead of re-testing infeasible values.
- Provide a `RacingOptimizer`-shaped facade so the runner drives the adaptive policy through the existing `propose`/`observe` lifecycle, with safe minimal semantics for racing-only scheduler hooks.
- Add a synthetic-surface test suite (no Docker/GPU required) covering unimodal, boundary, plateau, noisy, structural-branch/Pareto, OOM-boundary, resume round-trip, and efficiency-versus-naive-grid scenarios.
- Make the codebase test-runnable on Windows (portable file locking, fixture paths, fsync/connection handling) while preserving POSIX behavior.


## 0.2.2.post45 — 2026-08-14

- Prioritize earned F4/near-full finalists ahead of ordinary adaptive/breadth tail work once the current phase can execute them, while retaining the existing safety and protected-comparison priority lanes.
- Suppress remaining repetitions of optional cached-prefix workloads after two explicit workload-scoped full-reprocessing fallbacks in the same immutable candidate/workload/environment identity.
- Persist live cache-evidence overlays before suppression and retain the whole-trial classifier as the final audit layer.
- Account suppressed cache repetitions separately from reused and occupied-unusable evidence, including avoided logical/physical cost.
- Improve `watch` observability for cached follow-ups by showing cached prefix plus new prompt tokens explicitly.
- Preserve old-study compatibility through defaulted schema fields; semantic environment/config drift remains fail-closed.


## 0.2.2.post44 — 2026-08-14

- Fix the real llm-lab DEEP dry-run path to compute the same sentinel decision as live admission and pass the required `sentinel_run` argument into physical-cost planning.
- Correctly unpack physical candidate cost into base, sentinel, and planned-full components instead of treating the tuple as a scalar.
- Expose those three cost components plus the sentinel decision in dry-run JSON for auditability.
- Add a regression that exercises the exact POST43 live failure signature and requires keyword-only sentinel propagation.
- Preserve all POST43 environment-schema bridge, reconciliation, budget-extension, and existing-study doctor hardening unchanged.

## 0.2.2.post43 — 2026-08-14

- Added an authenticated historical config-schema bridge for environment fingerprints discovered during the real POST42 llm-lab acceptance.
- Made conservative from-zero phase planning informational (not blocking) for existing studies while preserving runtime incremental comparison feasibility as the hard admission gate.
- Included durable phase-budget extensions in existing-study planning output.
- Expanded DEEP dry-run output with environment compatibility, physical budget remaining, incremental candidate cost, and comparison feasibility.
- Added regression coverage for additive config-schema evolution, real config-change rejection, informational existing-study planning, and enriched dry-run output.

## 0.2.2.post42 — 2026-08-14

- Add truthful derived cache classification; explicit full-reprocessing/fallback evidence overrides protocol inference and semantically invalid optional cache workloads no longer enter cache-specific scoring or reuse.
- Add append-only schema-v9 physical-compute accounting and make phase/global admission use that ledger rather than legacy logical cost.
- Reconstruct historical physical compute from server/process logs when available, with provenance-labelled conservative reconstruction only where the forensic export omitted an artifact.
- Distinguish valid reused repetitions, occupied-but-semantically-unusable historical repetitions, and truly missing repetitions so admission cost matches what execution can actually run.
- Centralize promotion eligibility and semantic sentinel qualification; recovery cannot bypass the normal safety gate.
- Add durable atomic high-fidelity comparison reservations so a baseline cannot consume budget unless a protected comparable challenger can also be completed.
- Make zero-execution rescoring computation-only and preserve trial artifacts/telemetry.
- Align comparison completeness with required/optional workload semantics and the configured minimum comparable-weight coverage.
- Preserve raw-axis Pareto lineage across promotion generations and retain the row generation-specialist branch for F2 evidence.
- Unify near-full planning/runtime arithmetic and expose explicit edge/junction/memory thermal policy.
- Make reuse audit events idempotent and consume completed recovery allowances.
- Add copy-first, idempotent `reconcile-study` and auditable `extend-budget` operations without changing the original TOML fingerprint.
- Real POST41 acceptance reconstructs 660.993978 physical units already consumed, preserves the layer result at 1.663762 after invalid cache evidence is excluded, and proves the original DEEP/global caps cannot admit an orphan F3 baseline.

## 0.2.2.post40 — 2026-08-13

- Reopen fully measured `MissingBaselineEvidence` salvage rows in place after their exact-fidelity canonical baseline becomes available; score the original trial id without creating duplicate evidence.
- Preserve fresh-evidence ownership and historical normalized compute exactly once during same-row recovery.
- Drain durable persisted work whose incremental cost fits below the nominal F0 floor, including zero-cost reuse-only recovery, before declaring a phase cost-exhausted.
- Materialize missing recovery targets from the durable SQLite allowance after optimizer-state loss/rebuild.
- Persist exact reuse-aware running cost reservations so `watch` no longer displays full-fidelity cost for an admitted partial/reuse trial.
- Recompute authoritative phase/study normalized cost from SQLite after terminal transitions, preventing same-row recovery double charging.
- Add POST40 regressions for same-row reopen/idempotency, zero-cost tail admission, recovery-target materialization, and running reservation reporting.

## 0.2.2.post39 — 2026-08-13

- Add target-scoped, durable software-recovery phase budget allowances without mutating immutable study configuration.
- Make budget admission reuse-aware by reserving only missing compatible atomic workload executions.
- Calculate MissingBaselineEvidence recovery allowance from corrected committed compute and exact incremental same-fidelity baseline work.
- Prevent unrelated work from consuming recovery allowance and prioritize the recovery baseline before ordinary frontier work.
- After baseline recovery, prioritize the salvaged candidate so its committed raw executions can be scored without benchmark re-execution.
- Expose configured budget, recovery allowance, and effective ceiling in live progress.
- Bump optimizer evidence protocol to `adaptive-rebuild-v7`.
- Add POST39 regressions for reuse-aware admission, scoped allowance, recovery ordering, uniqueness, and durable audit events.

## 0.2.2.post38 — 2026-08-13

- Make a canonical same-fidelity baseline a hard execution prerequisite for every scored non-baseline candidate.
- Preserve that prerequisite even when the expensive baseline is budget-deferred, preventing a skipped baseline from exposing an unscorable deeper promotion.
- Recover POST37 `MissingBaselineEvidence` trials as superseded evidence carriers while preserving their committed raw workload executions for later reuse.
- Reconstruct and persist actual normalized cost from committed execution rows for late scoring/qualification failures instead of charging the full fidelity fallback.
- Count recovered superseded compute against hard budgets exactly once while excluding the failed row from racing/convergence evidence.
- Requeue recovered prerequisite-blocked candidates durably behind the canonical baseline.
- Bump the optimizer evidence protocol to `adaptive-rebuild-v6` so resumed studies rebuild under the corrected evidence/recovery semantics.
- Add dynamic F1→F2 prerequisite, committed-cost recovery, raw-execution salvage, single-requeue, and execution-guard regressions.

## 0.2.2.post37 — 2026-08-13

- Protect earned continuations of mandatory branch seeds ahead of deeper baseline/incumbent work.
- Fix STANDARD phase entry choosing F2 baseline before unvalidated F1 layer/row branches.
- Preserve POST20 high-fidelity budget-pressure behavior for ordinary non-branch promotion tails.
- Add live-shape regressions for initial STANDARD ordering and post-first-F1 re-prioritization.

## 0.2.2.post36 — 2026-08-13

- Require fresh objective workload executions for regression verification, finalist confirmation, and convergence accounting.
- Exclude reuse-only scored rows from minimum informative evidence, no-improvement patience, adaptive coordinate learning, incumbent selection, and score-derived promotion recovery.
- Persist `fresh-objective-execution-v1` evidence markers and lazily migrate older studies from durable workload-execution rows.
- Correct historical reuse-only confirmation rows that were promoted/pruned without new measurements; invalidate any qualification derived solely from those rows while preserving raw evidence.
- Preserve all fresh durable promoted branches across optimizer evidence-protocol rebuilds, including parallel `layer`/`row` continuations.
- Align StudyRunner, `watch`, and report stop-gate calculations on the same lane-local convergence implementation.
- Surface completed historical phases whose previous `credible convergence` reason is no longer supported under the corrected evidence rules.
- Preserve zero-weight long-context sentinels as safety/qualification evidence without allowing sentinel-only work to advance convergence.
- Add POST36 regressions for the audited QUICK score/reuse sequence and fresh-confirmation execution policy.

## 0.2.2.post35 — 2026-08-12

- Fix QUICK resume budget starvation caused by mixing StudyRunner execution fingerprints with RacingOptimizer proposal fingerprints in the scheduler exclusion set.
- Make scheduler proposal identity explicit and record both proposal and execution fingerprints in budget-defer diagnostics.
- Add an exact live-frontier regression for `F1, F1, F2, F0-layer, F0-row`.

## 0.2.2.post34

- Resume artifact reconciliation now uses a work-conserving fast path: already-registered artifacts with unchanged paths/kinds/sizes and no post-registration mtime change are not re-hashed before the scheduler can run.
- Added durable `resume-startup-progress.json` stage timing so live stalls identify the exact startup stage.
- Added regressions for unchanged-artifact no-rehash behavior, changed-size rehash behavior, and StudyRunner fast-path usage.
- Kept strict full artifact hashing as the default outside resume reconciliation.

## 0.2.2.post33

- Fixed resumed StudyRunner starvation caused by startup branch compaction/prioritization deleting durable queued work that carried stale provisional `seen` markers.
- Scoped durable-pending authority to the DB-aware resume path; SQLite reuse/failure checks remain authoritative.
- Added a real StudyRunner + SQLite integration regression for the live QUICK `9.458333` budget shape.
- Added `cleared_stale_seen` to queue-priority diagnostics.

## 0.2.2.post32

- Reconcile polluted/stale persisted optimizer frontiers on resume.
- Drain persisted frontier before generative proposals.
- Preserve affordable mandatory F0 work behind budget-blocked F1/F2 work.
- Add post31 scheduler starvation regressions.

## 0.2.2.post29 — 2026-08-12

- Adds hard `[gpu_topology] policy = "fixed"` membership constraints.
- Adds optional physical GPU UUID/Unique-ID pinning and fail-closed mapping checks.
- Prevents occupancy/recovery paths from shrinking fixed GPU membership.
- Adds configurable split-mode, tensor-split, main-GPU and MTP draft-device policy.
- Makes adaptive tensor-split refinement continuous within a configurable minimum share.
- Adds `[search] include_parameters` / `exclude_parameters` proposal filters.
- Surfaces fixed topology in `watch` and `search-status`.
- Adds a real P620/Qwen3.6 fixed-two-GPU example.

## 0.2.2.post27 — 2026-08-12

- Enforce phase and study normalized-cost budgets at admission, not only after work.
- Reserve known mandatory pre-score sentinel cost before starting a new trial.
- Suppress optional pre-score sentinels before rejecting an affordable candidate.
- Defer conditional post-score sentinels when their incremental cost cannot fit.
- Block promotion while required post-score sentinel validation remains pending.
- Preserve already-admitted sentinel reservations across clean pause/resume.
- Expose `sentinels.deferred_budget` in persisted study status.
- Add live-regression coverage for the observed 5 -> 11.708333 F0-unit smoke overrun.

## 0.2.2.post26 — 2026-08-12

- Makes phase convergence genuinely comparison-lane local: the stop gate is now
  governed by the highest-fidelity lane that independently satisfies the minimum
  comparable-evidence requirement, rather than a cross-lane maximum patience counter.
- Adds explicit adaptive evidence maturity. A one-point slice is now `observed`, not
  `learned`/`leader`; two empirical contenders must each receive the configured
  confirmation count before directional/bracket refinement can be treated as learned.
- Prevents multi-parameter interaction trials from being misattributed as marginal
  one-parameter evidence in OrderedExplorer. Their durable scores remain available to
  Pareto, promotion, and reporting logic.
- Makes MTP ordered-parameter refinement fail closed on unverified MTP evidence and
  drives those coordinates from generation throughput rather than the balanced
  composite, while leaving the production score itself unchanged.
- Excludes diagnostic-only controls from convergence evidence and scopes incumbent-child
  sentinel identity to the parent trial's own fidelity/comparison lane.
- Makes sentinel budget reservation use the candidate's comparison-lane evidence count
  rather than a cross-fidelity total.
- Aligns live progress with the exact lane that governs early stopping and exposes
  per-lane convergence statistics plus adaptive comparison readiness.
- Bumps optimizer-derived evidence to `adaptive-rebuild-v4`, causing post25 adaptive
  queues/explorers to be rebuilt from durable corrected outcomes on resume.
- Adds adversarial regression tests for cross-lane patience, adaptive confirmation
  maturity, interaction contamination, and reviewer false-positive claims.

## 0.2.2.post25 — 2026-08-12

- Scope baseline-relative normalization to the candidate's exact fidelity/comparison lane and bump the score protocol so post24-derived evidence is safely re-migrated.
- Record baseline fidelity/comparison provenance and fail closed on ambiguous unscoped baseline lookup.
- Harden minimal crash recovery, preserve explicit one-GPU device selection, and retain historical SQLite migration-backup naming compatibility.
- Verify derived-score migration against a copy of the captured QUICK study without changing raw benchmark, artifact, or environment evidence.

## 0.2.2.post24 — 2026-08-11

- Require a real effective baseline before baseline-relative scoring, and migrate compatible historical derived scores from immutable raw workload evidence on resume.
- Admit long-context sentinels only for meaningful same-fidelity improvements and count only usable scored outcomes toward convergence patience.
- Make adaptive numeric search scale-aware and tie-stable, require distinct evidence for specialist objective lanes, and deduplicate/prioritize baseline, branch, drift, and tensor-split work.
- Preserve completed samples across orderly interruption, requeue only unfinished work, and keep Docker cleanup diagnostics from hiding the primary outcome.
- Report evidence strength and each stopping gate explicitly instead of presenting sparse slices as learned conclusions.
- Preserve configuration/environment fingerprint semantics and existing compatible study provenance.

## 0.2.2.post23 — 2026-08-11

- Adds adaptive coordinate search over numeric llama.cpp parameters instead of limiting ordered tuning to coarse anchors.
- Numeric domains now support bounds and quantization, enabling values such as batch 6144/7168/9216 and MTP p-split 0.125.
- Directional search extrapolates while performance improves, confirms regressions, brackets turning points, and bisects toward a local optimum.
- Adds systematic frontier recovery around balanced, generation, prefill, and latency winners so existing studies can warm-start adaptive tuning.
- Adds explicit batch×ubatch and MTP n-max×p-split interaction probes.
- Adds adaptive coverage for MTP draft token count, p-split, optional n-min/p-min, draft cache/device/layer categoricals, CPU threads, poll, GPU queue count, cache and offload knobs when advertised by the exact runtime.
- Learned adaptive probes outrank restored low-fidelity breadth under budget pressure while all post19/post20 protected higher-fidelity scheduling remains intact.
- Adds durable adaptive optimizer state plus `adaptive-search.json` and `adaptive-frontier-recovery.json`.
- `watch` now surfaces learned adaptive slices and next probes.
- Adds `search-status --study-dir ...` to show the parameter values actually benchmarked, whether MTP itself varied, current adaptive learning, and the queue front.
- Study configuration/environment fingerprint material is unchanged; existing compatible studies can resume without relabeling.

## 0.2.2.post21 — 2026-08-11

- Make sequential pruning objective-lane aware for Pareto/diversity candidates instead of reusing the balanced composite gate.
- Prevent final racing from balanced-pruning a material objective-axis winner.
- Recover post20 sequentially-pruned Pareto evidence as same-fidelity `pareto_continuation` work that reuses completed executions.
- Preserve the Pareto lane across promotion and prioritize continuation as recovery work.
- Keep benchmark/scoring/fingerprint semantics unchanged.

## 0.2.2.post20 — 2026-08-11

- Finish protected max-fidelity work before lower-fidelity incumbent breadth under phase-budget pressure.
- Prevent an F1 child of the F0 incumbent from splitting the F2 balanced/Pareto frontier.
- Add a regression reproducing the live STANDARD ordering: F2 parent 35, F2 Pareto parent 36, then lower-fidelity work.
- Preserve post19 soft budget pressure and all post18 scoring/confidence semantics.

## 0.2.2.post19 — 2026-08-11

- Prevent higher-fidelity incumbent and Pareto promotions from starving behind restored FIFO breadth.
- Add phase-budget-aware information-priority queue ordering and audit artifact.
- Keep budget pressure soft so workload reuse can still make an apparently expensive promotion worthwhile.
- Add scheduler regressions reproducing the STANDARD queue starvation found after post18 reconciliation.

## 0.2.2.post18 — 2026-08-11

- Makes composite score confidence use the same resource-adjusted utility as the persisted trial score.
- Calibrates bootstrap intervals to the authoritative deterministic point score so racing and reporting share one objective.
- Migrates persisted post17 confidence from raw workload evidence without rerunning benchmarks.
- Adds objective-axis summaries for generation, prompt throughput, and latency.
- Preserves materially different objective winners as diversity candidates while keeping the balanced incumbent unchanged.
- Recovers already-pruned post17 objective-diverse candidates into a higher-fidelity `pareto_diversification` lane on resume.
- Makes the live progress banner report the installed package version and clarifies that record counts are phase-local.

## 0.2.2.post17 — 2026-08-10

- Consolidated multiple independent reviews against the actual post16 source.
- Added workload-stratified composite confidence and per-workload CIs.
- Hardened missing-GPU resume, RNG-state portability, diversity rescue, raw-vector
  sequential pruning, correctness fallback and cleanup journaling.
- Added explicit qualification-exclusion reporting.
- Kept experimental optimizer replacements out of the authoritative lifecycle.

# Changelog

## 0.2.2.post16 — 2026-08-10

- Require one identical confirmation retry before an OOM becomes a durable memory boundary; eliminate incidental substring OOM classification.
- Keep OOM confirmation inside one optimizer candidate budget while charging its real execution cost, and exclude provisional OOMs from convergence/branch coverage.
- Include `gpu_layers` in learned memory branches and intersect cache K/V domains with exact advertised llama.cpp enums.
- Use honest common repetition counts and a practical-effect promotion margin while preserving diversity winners.
- Make ROCm thermal sensor selection deterministic and protect evidence reuse against HIP-index-to-physical-GPU swaps; set CUDA PCI ordering.
- Scope GPU-contamination invalidation to atomic workload executions so clean repetitions remain reusable.
- Make non-repeatable proposal creation idempotent and make SQLite the authoritative event log with a committed-only JSONL mirror.
- Freeze drift-anchor reference and bound anchor history.
- Preserve the existing QUICK study config/environment fingerprints and benchmark protocol identity.

## 0.2.2.post15 — 2026-08-10

- Defer strategic long-context sentinels until after normal repetition blocks so
  sequential racing can prune dominated candidates before expensive zero-weight gates.
- Add a second branch-only sentinel admission gate: materially Pareto-dominated
  candidates keep their cheap evidence but skip a 65K sentinel without being falsely pruned.
- Count deterministic OOM/infeasible/policy/resource/correctness outcomes as durable
  branch evidence and reuse that coverage across progressive phases.
- Let convergence patience depend only on explicitly seeded structural branches;
  ordinary flash/KV-cache choices no longer form an impossible exhaustive checklist.
- Replace the initial Cartesian GPU-subset/split-mode queue with strategic topology
  coverage and compact stale branch seeds on resume.
- Map HIP/HSA runtime GPU indices to physical `rocm-smi cardN` telemetry identities by
  UUID/Unique ID for occupancy, cooldown, interference, release, and safety checks.
- Retire orphaned randomized schedule positions whenever a parent trial terminates.
- Preserve post13 benchmark-parser semantics and identical config/environment
  fingerprints for the existing compatible llm-lab study.

## 0.2.2.post14 — 2026-08-10

- Add sequential evidence-aware pruning at randomized repetition-block boundaries.
- Reject only catastrophic all-workload/all-objective losers after one full round;
  ordinary pruning still requires configured confidence evidence.
- Preserve workload-diverse candidates and exempt baselines, controls, anchors,
  confirmation, regression verification, and stress trials.
- Compare balanced common repetition counts across promoted and newly introduced
  workloads before making an early-stop decision.
- Persist skipped schedule positions, early-prune evidence, and normalized cost
  avoided without changing the post13 benchmark-parser evidence contract.
- Keep the study configuration schema unchanged so identical post13 study TOML
  retains the same canonical config fingerprint.

## 0.2.2.post13 — 2026-08-10

- Make drift anchors true remeasurements: exactly one fresh current-trial row is
  executed and historical rows cannot mask drift.
- Normalize incorrect, excluded, interrupted-parent, and GPU-contaminated
  executions to non-reusable evidence; schema v7 safely migrates existing rows.
- Re-arm failed randomized schedule entries for clean retry trials and allocate
  repetition indices past every previous attempt.
- Include parser and execution-protocol versions in evidence compatibility.
- Preserve and normalize multi-GPU tensor splits against the actual selected
  device set, including safe MTP draft-device remapping.
- Harden configuration, candidate, benchmark-row, Docker-race, atomic-write,
  bounded-output, and finalized-telemetry failure handling.
- Add Python 3.11/3.12 CI gates for pytest, Ruff, strict mypy, wheel build, and
  installed-wheel smoke testing.
- Make clean installation single-writer and transactional, with exact hashed
  transitive benchmark dependencies.

## 0.2.2.post12 — 2026-08-10

- Move confirmation of tokenizer-library version drift to the runtime CLI via
  `--confirm-tokenizer-library-change` for both `optimize` and `resume`.
- Accept changed tokenizer-library versions only when the persisted
  deterministic tokenizer self-test remains byte-for-byte identical.
- Keep the confirmation out of immutable `study.toml` fingerprint material, so
  an existing study can continue without rewriting its original configuration.
- Publish a complete source, test, documentation, wheel, and sdist bundle. This
  supersedes the wheel-only `0.2.2.post12-hotfix` delivery.

## 0.2.2.post11 — 2026-08-10

- Add a lock-protected `repair-study` command with a dry-run default and a
  transactionally consistent SQLite backup before mutation.
- Recover an optimizer process that disappeared mid-trial: mark the trial and
  active execution interrupted, exclude every completed sample from that
  incomplete trial from later reuse, retire stale schedule positions, and
  preserve every raw artifact.
- Allow an explicitly accepted active phase to be closed transactionally, then
  make `resume` select the next enabled phase instead of reopening a completed
  phase.
- Add `llama-autotune watch`, a compact five-second dashboard with the real
  attempted-trial count, all-record count, phase-only active time, convergence
  counter, current workload, owned-container health, and recent benchmark
  activity.
- Correct status progress: statically invalid, unsupported, infeasible,
  policy-ineligible, and merely proposed rows no longer inflate the phase trial
  budget. Total database rows remain visible separately.
- Display semantic llama.cpp build identity in reports without volatile ROCm
  initialization diagnostics; fingerprint material remains unchanged for
  compatibility with the existing study.
- Run the next phase under a supervisor that performs ownership-checked cleanup
  and stale-state reconciliation after any child exit.

## 0.2.2.post10 — 2026-08-10

- Reject `split_mode=none` before container start whenever multiple llama GPUs
  are selected; this prevents the full model and 256k KV cache from being
  allocated on a single 24 GiB GPU.
- Poll Docker liveness during readiness checks and report the real exit code
  immediately instead of waiting for the full startup timeout.
- Classify startup OOM evidence as an infeasible candidate and preserve it for
  deterministic failure reuse.
- Add a two-consecutive-startup-failure circuit breaker that pauses the active
  phase instead of repeatedly launching crashing containers.
- Install both SIGINT and SIGTERM handlers so background/nohup resumes stop and
  checkpoint reliably.
- Classify the ROCmFPX/MTP `failed to remove sequence` fatal marker as a
  correctness failure, never as valid benchmark evidence.
- Audit the known trials 4-13 before resume without rewriting historical data;
  installation aborts if any of them unexpectedly contains successful evidence.

## 0.2.2.post9 — 2026-08-10

- Make ROCm GPU identity deterministic across reboots by replacing substring
  matching with an explicit hardware-identity allowlist.
- Exclude dynamic PCIe clock state, clocks, power, temperature, utilization,
  used VRAM, and other optional telemetry from the environment fingerprint.
- Retain strict detection of GPU replacement, image, binary, model, tokenizer,
  benchmark-client capability, driver, kernel, and configuration changes.
- Authenticate existing studies against the former fingerprint schema before
  accepting normalized compatibility; the established environment identifier
  and all compatible benchmark evidence remain unchanged.
- Report the specific changed fingerprint components when resume is rejected.
- Remove obsolete release binaries, installation paths, and historical build
  directories from the distributable source tree.


## 0.2.2.post41
- Fix POST40 same-row recovery liveness: a completed source trial now satisfies the durable recovery target.
- Finalize normalized-cost-exhausted phases immediately after the last zero-cost recovery obligation drains.

## 0.2.2.post42 — 2026-08-13

- Treat cache reuse as evidence, not protocol completion: explicit full-reprocessing
  evidence overrides inference and historical rows can be reclassified append-only.
- Add schema-v9 derived ledgers for physical compute, cache classification, sentinel
  attempts, comparison reservations, durable lineage, trial assessments, budget
  extensions, and versioned reconciliation without rewriting historical evidence.
- Make physical-compute cost authoritative for phase/global admission and account for
  benchmark protocol legs, cache prefix/fallback work, correctness probes, sentinels,
  valid reuse, and avoided compute.
- Centralize promotion eligibility across live observation and recovery; semantic
  sentinel compatibility can no longer be bypassed by corrected-promotion recovery.
- Reserve minimum useful high-fidelity comparison sets atomically so an orphan
  baseline cannot consume budget needed by protected challengers or be followed by
  unrelated cheap tail work.
- Make zero-new-execution rescoring computation-only and preserve existing trial
  artifacts/telemetry.
- Replace the calibrated pseudo-CI with estimator-consistent descriptive uncertainty,
  make required evidence fail closed, and connect configured robust aggregation to
  the score estimator.
- Persist raw-axis Pareto lineage across promotion generations, including
  generation-specialist branches.
- Separate edge, junction/hotspot, and memory thermal policy; unify near-full-context
  planning/execution through one immutable tokenizer/template contract.
- Add copy-first `reconcile-study` and auditable `extend-budget` commands, idempotent
  reuse auditing, and automatic recovery-allowance consumption after recovery.
