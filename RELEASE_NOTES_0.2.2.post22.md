# llama-autotune 0.2.2.post22

## Adaptive Parameter Search

post22 turns the existing ordered-search scaffolding into a persistent adaptive tuner. The optimizer no longer has to choose only from coarse power-of-two anchors for numeric parameters. Numeric parameter specifications may expose a lower bound, upper bound and quantum; the adaptive explorer can then extrapolate in a profitable direction, confirm a regression, bracket the turning point and refine the bracket down to the configured quantum.

Example batch trajectory:

```text
2048 -> 4096 -> 6144 -> 8192
                     \ regression
                      -> confirm -> bracket -> 7168 -> ...
```

The same mechanism is used for compatible ordered dimensions such as batch size, ubatch size, CPU threads, poll, MTP draft token count, MTP p-split and optional MTP n-min/p-min. Coarse anchors remain useful for global escape probes, but they are no longer the only legal values.

## MTP is a real search dimension

When the exact llama.cpp binary advertises the corresponding flags, post22 can adaptively tune:

- `--spec-draft-n-max` from 1 through 16;
- `--spec-draft-p-split` from 0.0 through 0.5 in 0.025 increments;
- optional `--spec-draft-n-min` and `--spec-draft-p-min`;
- draft device, draft GPU-layer policy, and draft K/V cache type as categorical refinements.

MTP-required study policy is preserved. The diagnostic MTP-disabled control remains diagnostic-only.

## Objective-specific frontiers

On reconciliation, post22 discovers the highest durable balanced, generation-throughput, prompt-throughput and latency frontiers. It seeds cheap F0 refinements around those frontiers and tags their utility lane. This allows the layer/balanced branch and a row/max-generation branch to learn different local parameter optima rather than forcing one global setting.

## Interaction refinement

The recovery pass also adds local pair probes for the strongest known interactions:

- `batch_size × ubatch_size`;
- `mtp_draft_tokens × mtp_p_split`.

Subsequent one-dimensional adaptive observations continue from the measured points, so the process behaves like persistent coordinate descent with explicit interaction checks rather than a Cartesian grid.

## Budget and scheduling

post22 learned probes receive higher information priority than the old restored F0/F1 breadth tail, but they never jump ahead of protected higher-fidelity recovery, incumbent, Pareto, baseline or earned max-fidelity work. This retains the post19/post20 starvation fixes.

## Observability

`adaptive-search.json` persists learned slices, observations, best values and the next proposed point. `watch` shows a compact subset of that state. The new command:

```bash
llama-autotune search-status --study-dir /path/to/study
```

shows the parameter values actually benchmarked, trial counts per value, whether the MTP configuration itself has varied, current adaptive learning, and the prioritized queue front.

## Compatibility

No StudyConfig fields or benchmark/environment fingerprint inputs changed. post22 loads optimizer-state versions 1/2 and extends version-2 state with optional adaptive metadata. Existing post21 studies therefore remain compatible.
