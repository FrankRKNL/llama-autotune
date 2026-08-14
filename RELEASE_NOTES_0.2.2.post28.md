# llama-autotune 0.2.2.post28

post28 is a production-topology constraint release built on post27's hard normalized-
cost admission semantics. It was motivated by a real QUICK run where general-purpose
GPU-count exploration reached a three-GPU branch even though production is intentionally
fixed to one known two-GPU pair.

## Fixed GPU topology

A new `[gpu_topology]` table supports `policy = "fixed"` with an ordered HIP-visible
`devices` list. Fixed mode is enforced through configuration validation, search-space
construction, normalization and candidate validation. The optimizer cannot silently
shrink to one GPU or expand to three/four GPUs.

Optional `expected_physical_ids` pins runtime indices to stable GPU UUID/Unique-ID
identities and fails closed if discovery cannot authenticate the mapping or if it
changes.

`allow_reordering` can optionally explore only the reverse order of the same membership.
The default fixed preset for the audited Qwen3.6 lab disables reordering.

## Useful topology-local tuning

Fixed membership does not freeze useful llama.cpp tuning. post28 can independently tune:

- split mode within an explicit safe allow-list;
- asymmetric tensor split on the fixed GPU count;
- logical `main_gpu` within the fixed pair;
- MTP draft device within the fixed pair;
- the existing batch/ubatch, threads, KV cache, Flash Attention, scheduler, MTP and
  other capability-derived runtime parameters.

`minimum_tensor_split_share` bounds both initial anchors and adaptive simplex refinement.
The validator now accepts legitimate non-anchor adaptive tensor splits (for example
0.62/0.38) inside that safe region; previous categorical validation could reject such
continuous refinements.

## Search filters

A new `[search]` table provides optional `include_parameters` and `exclude_parameters`
lists. These affect proposal dimensions only. Fixed GPU membership remains protected
regardless of filters.

## Safety interactions

`gpu_occupancy.policy = "exclude-busy-gpus"` is rejected with fixed topology because it
would mutate hardware membership. Use `wait`, `fail`, or `allow-with-warning` instead.
Multi-GPU `split_mode = "none"` is rejected for fixed multi-GPU studies.

## Study compatibility

Changing from general topology search to a fixed production topology changes the study
configuration fingerprint. post28 intentionally does not rewrite an existing study in
place. Create a new labeled fixed-topology study. Existing measurements remain intact in
the prior study for audit/comparison, but are not silently pooled under the new policy.
