# llama-autotune 0.2.2.post41

POST41 closes the liveness gap discovered after POST40 successfully rescored a
MissingBaselineEvidence recovery in-place.

## Fixes

- Treat a successful `post40-same-row-zero-cost-rescore-v1` source row as satisfying
  its durable recovery allowance. The previous `id > source_trial_id` test belonged
  to the abandoned follow-up-trial design and could re-materialize the completed
  source forever.
- Add bounded quiescent phase finalization after terminal work. When recovery
  obligations are drained, no affordable persisted tail exists, and the phase/study
  normalized-cost ceiling is exhausted, the phase is atomically completed in the
  same scheduler cycle.
- Preserve the POST40 invariants: no new trial id, no new workload/objective
  executions, and no double-charging of historical compute.
- Optimizer evidence protocol bumped to `adaptive-rebuild-v8` so resume state is
  rebuilt under the corrected recovery semantics.
