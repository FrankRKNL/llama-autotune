# Optimizer selection

The target is not a smooth black-box function. It is a conditional, mixed
search space with structural GPU branches, ordered knobs, hard invalid regions,
heteroscedastic measurements, expensive failures, and four unequal fidelity
levels. A useful optimizer must therefore cooperate with lifecycle safety,
persist exact evidence, and treat failed trials as information.

## Compared approaches

| Approach | Strength here | Limitation here | Role |
|---|---|---|---|
| Exhaustive grid | Complete on a tiny discretization | Combinatorial cost; spends heavily in invalid branches | Simulator reference only |
| Random search | Strong coverage baseline; easy to reproduce | Ignores order, confidence, fidelity, and known interactions | Exploration component and simulator baseline |
| Coordinate/hill search | Efficient near one smooth incumbent | Gets trapped by categorical branches and local optima | Local mutation component |
| Bayesian optimization with a GP | Sample-efficient on low-dimensional smooth spaces | Awkward mixed conditionals, failures, non-stationarity, and large categorical branches | Not selected |
| Optuna TPE | Mature ask/tell, conditional parameters, persistent studies | Promotion, Docker safety, resource gates, and drift still need project logic | Optional proposal adapter |
| SMAC3/ConfigSpace | Strong mixed/conditional modeling and intensification | Heavier dependency and still cannot own target-specific safety/qualification | Evaluated, not a dependency |
| Successive Halving/Hyperband/BOHB | Allocates budget well across fidelities | Assumes comparable resource ladders; cannot weaken the fixed 256K/one-slot contract | Promotion policy inspiration |
| Trust-region/local BO | Good late-stage refinement | Needs a credible local metric and branch-specific encoding | Ordered refinement inspiration |
| Confidence-aware racing | Handles noisy repeats, early rejection, anchors, and explicit gates | Needs deliberate structural proposals to avoid myopia | Selected orchestration core |

The built-in optimizer combines mandatory controls, topology branch seeds,
conditional random exploration, interaction tests, ordered bracket/refinement,
diverse-incumbent mutation, confidence-aware racing, periodic anchors, and
randomized finalist confirmation. Its queue, RNG, OOM boundary, drift history,
and observed trial IDs are serializable.

## Why lifecycle remains project-owned

An external optimizer may propose values, but it cannot bypass:

- capability discovery from the exact image;
- typed conditional and hard safety constraints;
- fixed 262,144 context, one slot, and benchmark concurrency one;
- exact-ID plus ownership-label container cleanup;
- endpoint, correctness, resource, MTP, restart, and near-full gates;
- SQLite and raw-artifact persistence;
- environment-fingerprint validation on resume.

The optional Optuna bridge uses multivariate grouped TPE through ask/tell. A
failed execution is reported as a failed optimizer trial while its detailed
classification remains in the project database. This keeps the backend
replaceable without splitting the evidence trail.

## Offline evidence

`llama-autotune simulate` exercises categorical and ordered interactions,
multiple local optima, non-monotonicity, invalid/OOM/crash regions,
heteroscedastic noise, multi-fidelity cost, drift, and multiple objectives. It
compares adaptive racing with random, grid, hill-climbing, and stepping
baselines and checks optimizer state round-trips deterministically.

Primary references:

- [Optuna samplers](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html)
- [Optuna ask-and-tell](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/009_ask_and_tell.html)
- [SMAC3 documentation](https://automl.github.io/SMAC3/latest/)
- [Hyperband](https://www.jmlr.org/papers/v18/16-558.html)

## Objective-lane sequential pruning (post21)

Candidates admitted through `pareto_diversification` are not judged by the balanced
composite during sequential early stopping. After comparable positive-weight workload
evidence exists, the candidate is assigned to the objective where it is most competitive
with the same-fidelity frontier (`generation_tps`, `prompt_tps`, or the configured latency
metric). It is pruned only if, after the minimum repetition depth, it has lost even that
specialist lane by the diversity margin. Catastrophic all-objective domination remains a
separate safety prune.

A historical Pareto trial that post20 pruned only through the balanced sequential gate is
recovered as `pareto_continuation` at the same fidelity. Workload evidence is keyed by the
same candidate fingerprint, so completed executions are reused and only skipped samples
are added. The original historical trial remains unchanged.
