# post31 — frontier-first scheduling

Invariant: a running phase may not starve affordable persisted work behind temporarily unaffordable proposals.

On restore, the durable queue is normalized. During scheduling the existing frontier is scanned first with the current invocation's budget-blocked fingerprint set. Only after no persisted candidate remains eligible does proposal generation fall back to adaptive/random discovery.

This is intentionally a scheduling/runtime fix. Existing evidence and protocol IDs remain compatible.
