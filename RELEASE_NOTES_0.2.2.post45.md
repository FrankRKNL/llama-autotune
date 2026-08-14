# llama-autotune 0.2.2.post45

POST45 is an efficiency and frontier-priority release derived from the exact POST44 source captured in the 2026-08-14 live DEEP forensic snapshot.

## Why this release exists

The POST44 live DEEP run proved that progressive evidence reuse, adaptive probes, cache-semantic exclusion, and atomic F3 comparison reservations were working. The forensic snapshot also exposed two avoidable compute risks:

1. An earned F4/near-full finalist could remain in `finalist_pool` until the ordinary adaptive/breadth queue drained, risking starvation under a finite DEEP budget.
2. Optional cached-prefix workloads continued all configured repetitions even after repeated explicit server-log evidence showed full prompt re-processing, producing no cache-specific scoring evidence while consuming substantial physical compute.

## Fixed

- Eligible near-full finalists are released into the normal priority queue immediately. Existing safety, strategic-branch, incumbent, Pareto, baseline, and budget-pressure ordering remains authoritative.
- Optional cache-specific workloads stop scheduling remaining repetitions only after **two explicit** workload-scoped full-reprocessing fallbacks by default.
- A single fallback never suppresses later repetitions.
- Explicitly required cache workloads never use this suppression policy.
- Cache fallback is classified and durably overlaid per completed execution before any repeat is suppressed; the existing whole-trial classifier still appends the final audit classification.
- Resume planning recognizes prior explicit fallback overlays and does not silently resurrect intentionally suppressed repetitions.
- Physical admission accounting has a distinct `suppressed_repetitions` ledger. Suppression is not misrepresented as cache reuse or as already-occupied evidence.
- `watch` now renders cache workloads as cached prefix + new prompt, making `pp=` semantics much clearer.

## Compatibility

Two defaulted config fields are added:

- `optimizer.prioritize_near_full_finalists = true`
- `cached_workloads.stop_after_explicit_fallback_repetitions = 2`

Existing studies omit these fields and therefore normalize to the new defaults through the existing authenticated config-schema bridge. Real semantic configuration/environment changes remain fail-closed.

## Migration posture

Do not hot-swap the Python code under a running POST44 optimizer process. Finish or gracefully pause the current protected F3 comparison, then run the POST45 live recheck on a copy before resuming the real study with POST45.
