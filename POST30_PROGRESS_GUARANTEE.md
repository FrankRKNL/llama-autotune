# post30 budget-scheduler progress guarantee

For one optimizer invocation, a candidate fingerprint rejected by normalized-cost admission is excluded from every subsequent proposal path for that invocation. This includes durable queue work, finalist work, and generated/random fallback work.

A blocked candidate is not permanently discarded: it is returned to the durable frontier and may be reconsidered on a later invocation or phase when the budget state changes.

The intended ordering under budget pressure is therefore:

1. reject/defer unaffordable protected work;
2. continue scanning/proposing other unique work;
3. execute the first admissible candidate;
4. stop only when no unique admissible work remains or another phase stop gate applies.

Deferred-work diagnostics are aggregated by stable key so a scheduler defect cannot create an unbounded JSON event list.
