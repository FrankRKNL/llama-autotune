# post27 budget hard-cap remediation

## Root cause

post26 checked whether already-consumed normalized cost had reached a budget before
admitting the next trial. It also contained a budget-aware sentinel policy, but
mandatory sentinel reasons (`baseline`, `pre-promotion-gate`, and memory-feasibility
gates) intentionally bypassed optional-sentinel suppression. As a result, a candidate
could be legal at admission while its known mandatory sentinel made the combined work
exceed the phase cap.

## Invariant introduced

For every *new* admission:

`known_required_cost <= phase_remaining` (when a phase cost budget is configured)

and
`known_required_cost <= study_remaining`.

Known required cost includes the full candidate fidelity cost plus any pre-score
sentinel that the policy has already determined must run. Optional sentinels may be
suppressed to preserve budget for the candidate and required minimum evidence.

Conditional post-score work cannot be known before measuring the candidate. It is
therefore subject to a second hard-cap check immediately before execution. Insufficient
room results in durable deferred evidence rather than silent overspend.

## Resume invariant

Already admitted atomic work is not retroactively cancelled. A persisted workload
execution, phase schedule, or scheduled sentinel event proves admission. This retains
the existing crash/pause semantics while making all *new* work fail closed.
