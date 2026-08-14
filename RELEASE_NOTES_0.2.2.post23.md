# llama-autotune 0.2.2.post23

Capability-derived A-Z parameter audit and expanded adaptive search.

- block-aware llama-server help parsing; aliases are read only from option declarations
- full multi-line allowed-value parsing for ROCmFP4/ROCmFPX/turbo KV types
- documented llama.cpp defaults retained for adaptive seeding of unset parameters
- corrected MTP p-min domain to 0..1 (default 0.75 on the audited R8 build)
- expanded MTP draft threads, batch threads, priorities, polling, CPU strictness and backend sampling
- expanded main runtime scheduling/toggles and pairwise adaptive interactions
- new `parameter-status --config` fail-closed audit: every advertised option is explicitly classified
- semantic-changing and risky options remain immutable/guarded/excluded instead of entering random search
