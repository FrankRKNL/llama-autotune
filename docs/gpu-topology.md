# GPU topology policy (post28)

`[gpu_topology]` separates a production hardware constraint from the runtime knobs
that remain tunable inside that constraint.

## General topology search

```toml
[gpu_topology]
policy = "search"
devices = []
expected_physical_ids = []
allow_reordering = true
split_modes = []
tune_tensor_split = true
minimum_tensor_split_share = 0.25
tune_main_gpu = true
tune_mtp_draft_device = true
```

This preserves the historical behavior: representative GPU memberships/counts can be
explored when the exact production topology is not yet known.

## Fixed production topology

```toml
[gpu_topology]
policy = "fixed"
devices = [0, 1]
expected_physical_ids = ["GPU-...", "GPU-..."]
allow_reordering = false
split_modes = ["tensor", "layer", "row"]
tune_tensor_split = true
minimum_tensor_split_share = 0.25
tune_main_gpu = true
tune_mtp_draft_device = true
```

In fixed mode:

- every runtime candidate is constrained to the configured HIP-visible membership;
- the candidate validator rejects an explicit attempt to escape that membership;
- `exclude-busy-gpus` is forbidden because it would silently shrink the topology;
- multi-GPU `split_mode=none` is forbidden;
- OOM confirmation retries repeat the same topology instead of removing a GPU;
- `main_gpu` and MTP draft-device domains use logical indices inside the selected set;
- tensor-split anchors and adaptive simplex refinement use only the selected GPU count;
- `minimum_tensor_split_share` is enforced on both anchor and adaptive splits;
- optional physical IDs fail closed if the runtime-to-physical mapping changes.

`allow_reordering=true` permits only the configured membership in the original and
reverse order. It never adds or removes GPUs.

## Search filters

`[search]` filters *proposal dimensions*, not runtime correctness or immutable policy:

```toml
[search]
include_parameters = []
exclude_parameters = []
```

An empty `include_parameters` means capability-derived automatic search. If it is
non-empty, only named dimensions are tuned. `exclude_parameters` then removes named
dimensions. The fixed `gpu_subset` guard is retained even when filters are used.

Examples:

```toml
[search]
include_parameters = [
  "batch_size",
  "ubatch_size",
  "tensor_split",
  "mtp_draft_tokens",
  "mtp_p_split",
]
exclude_parameters = []
```

or:

```toml
[search]
include_parameters = []
exclude_parameters = ["mlock", "mmap"]
```
