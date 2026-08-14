# Post26 expert-review remediation

This release reconciles the independent post25 expert feedback against the source code
and implements only findings that survived direct verification.

## Confirmed and fixed

1. **Cross-lane early stopping:** post25 stored lane-local patience but governed the
   stop gate with the maximum counter across lanes. post26 requires one lane to satisfy
   the minimum comparable-evidence count and selects the highest-fidelity eligible lane
   to govern patience.
2. **Weak adaptive evidence:** one observation is no longer presented as learned. A
   local neighbour may be acquired, but the two empirical contenders must each reach
   `ordered_confirmation_runs` before learned directional/bracket refinement.
3. **Interaction contamination:** multi-parameter child trials are not written into a
   one-dimensional OrderedExplorer.
4. **Unchanged-parameter attribution:** a parent-child result can update only the
   ordered parameter that actually changed.
5. **MTP learning hygiene:** MTP coordinates require verified MTP evidence and use
   generation throughput as their adaptive signal.
6. **Diagnostic convergence contamination:** diagnostic-only controls cannot satisfy
   phase convergence.
7. **Sentinel comparison leakage:** incumbent-child identity is resolved in the
   parent's own comparison lane; sentinel budget reservation is lane-local.
8. **Observability:** progress distinguishes total informative evidence from the
   governing lane and holds old weak adaptive claims as observed/not comparison-ready.
9. **Resume compatibility:** optimizer-derived evidence protocol is bumped to
   `adaptive-rebuild-v4`, so post25 score-derived queues/explorers are rebuilt from
   durable outcomes before further optimization.

## Review claims deliberately rejected

- **"Comparison signatures omit workload weight"** — false. The current signature
  already hashes workload weight along with workload identity, fidelity, repetitions,
  content/cache semantics and workload type. A regression test now protects this.
- **"Any cross-fidelity workload reuse is invalid"** — too broad. Exact raw workload
  evidence reuse remains intentional when effective candidate, environment fingerprint,
  benchmark-definition fingerprint and required repetition count match. Fidelity is a
  budget/evidence level and does not automatically make the same physical measurement
  incomparable.
- **"5/5/3 raw metric arrays necessarily cycle through modulo"** — the cited concrete
  failure does not occur because scoring uses the common minimum repetition count.
- **Lowering the practical-improvement threshold below the observed noise floor** was
  not adopted. Marginal differences should receive more evidence, not be made easier to
  call improvements.

## Architectural recommendations intentionally not disguised as bug fixes

The expert feedback about multivariate global search, formal expected-information-per-
second acquisition, richer Pareto-first control, predictive feasibility models and a
possible TPE/Bayesian proposal source remains valuable. These are larger optimizer
experiments, not correctness patches. post26 keeps the trusted lifecycle/evidence core
and makes the current coordinate learner materially more conservative so those future
architectural alternatives can be evaluated against an honest baseline.

## Verification

- `python -m compileall -q src tests`: pass.
- 304 pytest tests collected.
- 303/304 execute successfully in the review sandbox.
- The remaining test requires the real `llama-benchy==0.4.0` executable, which is not
  installed and cannot be fetched because the sandbox has no network access.
- Focused post22/post24/post26 optimizer, persistence and reporting regressions: pass.
- Captured post25 -> post26 optimizer-evidence migration on a copy: pass.
- Captured raw `workload_executions`, `workload_metrics`, `artifacts`, and
  `environment_snapshots` hashes are unchanged by the post26 migration replay.
- `ruff`/`mypy` could not be installed because the sandbox has no package-network
  access; changed Python files were compile-checked and kept within the configured
  100-character line limit.
