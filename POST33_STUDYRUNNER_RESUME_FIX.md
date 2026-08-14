# post33 — DB-aware startup frontier preservation

The durable optimizer queue is pending work on resume. Provisional `seen` membership must not erase queued work before SQLite has a chance to decide whether the work is an exact duplicate, reusable failure, or genuinely executable candidate.

The invariant for the StudyRunner resume path is:

1. restore optimizer state;
2. reconcile durable queue;
3. compact strategic branch seeds without deleting stale-seen queued work;
4. prioritize the durable queue with the same semantics;
5. let SQLite reuse/failure checks decide whether a popped candidate is already satisfied;
6. budget-defer unaffordable work and continue to affordable work;
7. create a real `trials` row before execution.

Normal standalone optimizer behavior continues to treat `seen` as an execution-identity guard.
