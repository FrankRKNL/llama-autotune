# post29 work-conserving budget admission

## Live defect

The post28 fixed-two-GPU acceptance study ended QUICK with 9.45833 normalized-cost
units remaining because the next F1 proposal required 10.4167 units. The durable
optimizer queue still contained F0 `layer`, `row`, and adaptive-refinement work with
base cost about 1.0, including mandatory branch coverage.

## Correct invariant

A hard budget is an admission cap, not a FIFO phase-stop condition. An unaffordable
candidate must be deferred while any other scientifically eligible candidate can fit.
The hard cap remains strict: post29 never starts work whose required known cost exceeds
the remaining phase or study budget.

## Resume compatibility

The change is scheduler-only. Score, comparison, normalized-cost, adaptive-evidence,
fixed-topology, tokenizer, and benchmark protocols are unchanged. A post28 study may
therefore be explicitly run again with `--phase quick` under post29. The phase row is
reactivated, existing evidence stays intact, and normalized-cost accounting starts from
the already consumed QUICK cost.

For the observed acceptance study this means post29 starts with approximately 9.45833
QUICK cost remaining, not a fresh budget of 40.

## Diagnostics

When work is deferred, `budget-deferred-work.json` records the candidate fingerprint,
fidelity, proposal reason, required cost, phase/study remaining cost, and admission
reason. `doctor --config` additionally reports phase budget feasibility without treating
a multi-fidelity plan as invalid merely because the configured minimum cannot be met by
full-fidelity trials alone.
