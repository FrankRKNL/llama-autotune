# llama-autotune 0.2.2.post15

Release date: 2026-08-10

## QUICK-informed progressive racing

Post15 incorporates the evidence from the completed Qwen3.6/ROCmFPX QUICK
campaign. The main goal is to spend benchmark time on discriminating evidence
instead of repeatedly proving that already-weak or impossible branches are weak.

- Defer long-context sentinels until after normal randomized repetition blocks.
  Sequential pruning can therefore reject a clearly dominated candidate before a
  zero-weight 65K gate consumes minutes of GPU time.
- Add a separate deferred-sentinel admission decision for branch-discovery-only
  gates. If a candidate is materially worse in generation, prompt processing, and
  latency on every cheap scored workload, its cheap evidence is retained but the 65K
  gate is skipped. Any objective trade-off, missing metric, cadence, promotion, memory,
  baseline, or incumbent-safety reason forces the sentinel to run.
- Keep benchmark executions atomic. Post15 still never aborts an in-flight
  request from a partial token-rate observation.
- Treat deterministic branch failures such as OOM, infeasible, unsupported,
  policy-ineligible, thermal/resource, and correctness failures as durable branch
  exploration evidence. They no longer keep phase early stopping blocked.
- Reuse branch-coverage evidence across progressive phases. A topology explored
  in QUICK remains explored in STANDARD/DEEP when the immutable study and
  environment fingerprints are unchanged.
- Align convergence with explicit structural branch coverage. `flash_attention`
  and KV-cache categories remain searchable optimization dimensions but no longer
  block patience merely because every possible categorical value was not exhausted.
- Replace the initial full `gpu_subset × split_mode` Cartesian queue with
  strategic topology coverage plus one representative seed for each alternate
  split mode. The concrete llm-lab config drops from 52 branch seeds to 9 while
  retaining baseline order, reverse order, GPU-count scaling, a disjoint pair,
  full-device order/reverse order, and split-mode coverage.
- Compact stale post14/post13 Cartesian branch seeds when an existing
  `optimizer-state.json` is restored. Higher-fidelity promotions are placed ahead
  of leftover smoke topology seeds; non-branch proposals are preserved.
- Automatically mark pending/running randomized schedule entries `skipped` when
  their parent trial reaches a terminal state, removing orphaned schedule rows.

## Physical ROCm GPU identity

ROCm exposes two index namespaces that are not guaranteed to match:
`HIP_VISIBLE_DEVICES`/HSA runtime order and `rocm-smi cardN` telemetry order.
Post15 parses GPU-agent UUIDs from `rocminfo`, joins them to rocm-smi Unique IDs,
and records a runtime-to-physical-card map.

Pre-trial occupancy, cooldown, busy-GPU exclusion, interference detection,
post-trial VRAM release, and resource assessment now target the mapped physical
cards. Trial resource summaries also retain the logical runtime indices, mapping,
observed active cards, and whether the map was independently validated by VRAM
delta.

The mapping is discovery/telemetry metadata, not additional environment identity:
the stable hardware inventory already fingerprints the physical GPU Unique IDs.

## Compatibility

Post15 adds no study-config fields and does not change benchmark parsing or
measurement semantics. For the completed llm-lab QUICK study, post14 and post15
both produce:

- config fingerprint: `f1d30ce601d4465864b87c877867b92e57b9cd0d9218c96f60a3cf6a678e6f5b`
- environment fingerprint: `43eaf4599c74c56edb4514b007e7a39631f56f0f3d6f559ba15885b44dd68a7f`

The benchmark parser/protocol identifier intentionally remains `0.2.2.post13`.
Existing compatible executions therefore remain reusable evidence.
