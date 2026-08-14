# llama-autotune 0.2.2.post18

Post18 is a targeted scoring/racing correctness release discovered from live STANDARD evidence.

## Fixed

A trial's persisted score already included memory-headroom, thermal, stability, and correctness resource factors, but post17's newly computed bootstrap confidence interval did not. As a result, racing could select an incumbent using a resource-adjusted score while promoting/pruning using a performance-only interval.

Post18 applies the exact same bounded resource multiplier to every composite bootstrap draw and calibrates the interval around the authoritative persisted point score. Historical post17 confidence is re-derived from existing raw workload evidence on resume; no benchmark rerun is required.

## Objective diversity

Post18 stores a positive-weight workload objective summary for generation throughput, prompt throughput, and configured latency. A candidate that sets a material (>=5%) same-fidelity record on one objective can be preserved as a diversity operating point even when it loses the balanced composite race. This is intentionally not a replacement for the balanced incumbent.

Previously pruned post17 candidates that meet this rule, are not sequentially pruned, and have no disqualifications are re-queued at the next fidelity as `pareto_diversification`. Historical trial statuses are not rewritten.

## Compatibility

This release changes derived optimizer evidence, not model/workload/environment compatibility. Existing measurements remain reusable.
