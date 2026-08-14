# Review consolidation — llama-autotune 0.2.2.post17

Several reviews were produced against different points in the post13-post16
hardening sequence. They were not treated as votes. Current post16 source and
reproducible tests were used as the arbiter.

## Claims already solved before post17

The older claims that the tuner has no structural parameter validation, treats
GPU indexes as interchangeable integers, has no confidence-aware racing, runs
long-context sentinels uniformly, lacks OOM-region learning, has no startup
orphan cleanup, or lacks a pre-trial thermal/cooldown gate do not describe
post16. Those mechanisms remain unchanged in post17.

## Accepted and implemented

1. Unequal workload repetition depths were throwing away valid uncertainty
   information in composite confidence. Post17 uses independent workload-level
   resampling and exposes per-workload CIs.
2. Resume must fail closed when a previously authenticated physical GPU topology
   becomes missing or unverifiable, not only when two IDs swap places.
3. Serialized CPython RNG state is version-sensitive. Optimizer-state v2 records
   and checks the Python major/minor version while accepting legacy v1 once.
4. Diversity rescue was too permissive. Weight-zero sentinels cannot rescue a
   candidate and a material 5% component lead is required.
5. Catastrophic pruning now consumes raw benchmark vectors when available rather
   than trusting a scalar aggregate that can hide the actual run distribution.
6. Long-context sentinel failure is a qualification gate, not a weighted
   performance objective; reports now make that exclusion explicit.
7. Cleanup evidence is journaled before destructive removal and finalized after.
8. A future runtime advertising `--no-mlock` is handled symmetrically.
9. The correctness sentinel retries a length-limited first answer using the
   larger fallback budget.

## Reviewed and intentionally retained

- Strict tokenizer compatibility is intentionally fail-closed. A library change
  does not become compatible merely because a reviewer prefers convenience.
- Confirmed OOM evidence stays conservative and branch-specific; the post16
  confirmation retry is retained.
- SQLite remains authoritative and JSONL remains a derived human audit mirror.
- Lifecycle recovery, triple-label Docker ownership, cache evidence requirements
  and near-full qualification remain unchanged because the source-traced review
  explicitly found them strong.
- Cache-type capability intersection remains fail-closed when discovery
  advertises no supported enum values. Treating an empty advertised enum as
  "support everything" would be less safe.

## Deferred for controlled experiments

- Optuna/TPE/GP/NSGA-II backend activation.
- Hyperband/BOHB or a replacement scheduler.
- Model-based acquisition and transferable performance surfaces.
- Warm container pools / server reuse.
- Static VRAM rejection models.
- Re-enabling ordered parameter exploration at higher fidelity.
- Automatic client CPU isolation, because changing affinity changes measurement
  conditions and therefore requires an explicit benchmark-environment contract.
- Large `study.py` decomposition and evidence-store consolidation.

These are not rejected ideas; they require replay/simulator experiments and, for
measurement-affecting changes, a new evidence-compatibility boundary.
