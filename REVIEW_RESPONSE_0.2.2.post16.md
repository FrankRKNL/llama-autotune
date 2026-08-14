# Post15 independent review response

This document maps the ten concrete correctness findings in the independent post15
review to post16 actions.

| Finding | Post16 response |
| --- | --- |
| C-1 OOM poisoning | Fixed: strict capacity signatures, one confirmation retry, only confirmed OOM becomes durable memory evidence. |
| C-2 thermal sensor nondeterminism | Fixed: named sensors retained; canonical temperature chosen by stable priority. |
| C-3 lenient promotion / cache enum | Fixed: practical promotion margin; cache domains intersect exact advertised enums. |
| C-4 repetition inflation | Fixed: common minimum raw repetition count. |
| C-5 `gpu_layers` missing from memory branch | Fixed: `gpu_layers` added to branch identity. |
| C-6 GPU attribution fragility | Strengthened: non-empty fallback, persisted runtime-to-physical topology guard, CUDA PCI ordering. ROCm UUID matching remains preferred. |
| C-7 drift reference decay | Fixed: immutable first-anchor reference plus bounded diagnostic history. |
| C-8 JSONL ahead of SQLite | Fixed: SQLite authoritative; JSONL regenerated atomically from committed rows. |
| C-9 trial-wide contamination invalidation | Fixed: invalidate only contaminated atomic execution(s), recompute only affected aggregates. |
| C-10 PROPOSED idempotency | Fixed: matching non-repeatable PROPOSED insertion reuses the durable row. |

The review's architectural observations about `study.py` size and dual evidence stores
are accepted as technical-debt items, not mixed into this correctness release. A large
module split or storage consolidation immediately before STANDARD would increase
migration risk without improving the already-collected QUICK evidence.
