# llama-autotune 0.2.2.post44

POST44 is a narrow live-acceptance fix on top of POST43. The POST43 recheck proved that reconciliation, physical accounting, cache reclassification, budget extensions, tokenizer compatibility, and existing-study doctor semantics were working on the real llm-lab. It then exposed one dry-run-only call-site defect before any benchmark could start.

## Fixed

- DEEP `--dry-run` now evaluates the same semantic sentinel decision as live admission.
- The dry-run passes `sentinel_run=` explicitly to `_incremental_candidate_cost()`, matching the method's current safety contract.
- The returned `(base_cost, sentinel_cost, planned_full_cost)` tuple is unpacked correctly.
- Dry-run JSON now includes total incremental cost, base incremental cost, sentinel incremental cost, planned-full physical cost, and the sentinel decision/reasons.
- A regression test reproduces the exact POST43 live failure and would fail if the keyword-only sentinel contract drifts again.

## Safety posture

No benchmark is started by the recheck. The real study remains untouched until a copy-only POST44 recheck passes. All POST43 environment-fingerprint schema-bridge protections remain fail-closed for real semantic/environment changes.
