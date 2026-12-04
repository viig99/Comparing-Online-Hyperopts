# Comparing online hyperparameter optimizers

This project evaluates discrete hyperparameter optimizers for two jobs: earning reward while experimenting and recommending a good configuration after a fixed budget. A separate resource-allocation suite evaluates ASHA on synthetic learning curves.

## Setup

Use Python 3.10 or newer and [uv](https://docs.astral.sh/uv/). From the repository root, create the environment and install the dependencies.

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

If `.venv` already exists, start with the activation command. The test suite uses Python's built-in `unittest`.

```bash
python -m unittest discover -s tests -v
```

## Run evaluations

```bash
# Compare stationary, sparse near-tie, additive, and interaction landscapes.
python -m evals

# Compare three policies on the two structured landscapes and collect latency.
python -m evals bandit --scenario additive --scenario interaction \
  --policy round-robin --policy thompson --policy factorized \
  --budgets 250 1000 2500 10000 --repeats 20 --seed 42 --timing \
  --json eval-results/structured.json

# Compare ASHA with synchronous halving and random full-budget evaluation.
python -m evals halving --workers 4 --budgets 64 128 256 512 \
  --json eval-results/halving.json
```

Each command prints the paths to its PNG charts in `eval-results/`. Use `--format svg` for vector charts, `--output-dir PATH` to choose where charts are written, and `--no-charts --json PATH` for raw results alone. `python test.py` also runs the bandit suite. Use `python -m evals --help` for all options.

### Reading the charts

- **Recommended arm gap** is the difference between the optimal arm's expected reward and the recommendation's expected reward at that budget. Tied optimal arms all count as best.
- **Cumulative pseudo-regret** adds the optimality gap of every configuration served during the run. It measures reward lost while experimenting.
- **Near-optimal rate** is the fraction of replicates whose recommendation is within `--epsilon` of optimal. **Distinct arms sampled** shows how widely a policy explored.
- **Latency** charts show p95 for `sample()` and `update()` separately. JSON includes p50, p95, and p99 at each checkpoint, plus the number of Top-Two draws that exhausted their retry limit.
- **Resource allocation** charts show the final-fidelity gap of the recommendation, simulated elapsed time, spent resource, and the fraction of recommendations backed by a full-budget evaluation. A policy that exhausts its schedule carries its final result and spent resource forward. The random full-budget baseline first recommends an arm after a full evaluation completes.

Each line shows the mean across paired replicates. Where a panel has shading, the band extends from the 25th to the 75th percentile of the seed-level results. Timing depends on the machine. Re-use the seed and NumPy version to replay the reward and policy traces.

### Scenarios and policies

The bandit simulator models each impression as no click, a click at rank one, or a click at rank two. Rewards are `0`, `1`, or `0.5`, with known arm means. Each policy sees the same seeded scenario and per-impression random draws and has its own seeded RNG. Every checkpoint comes from a single run through the largest requested budget. Uniform random and balanced round-robin allocation provide baselines.

- **Stationary** has independent arm means and a clearly better arm. **Sparse near tie** has fewer clicks and two nearly equal best arms.
- **Additive** and **interaction** use a 64-arm Cartesian grid. The former rewards pooling information across parameter values. The latter can favor a combination whose individual values look weaker in isolation.
- The bandit suite uses ASHA as a stationary elimination heuristic with mean scores at rungs of 4, 16, and 64 observations. Population search uses 16 members and waits for 20 observations before a member is eligible for replacement.
- The resource suite uses rungs at 2, 8, and 32 units and matches schedulers on completed resource units. **Predictive** learning curves make early scores informative. **Late winner** gives the final optimum a weak start. A single scheduler coordinates heterogeneous workers, with one unit in flight per arm.

## Example results

### Stationary rewards

The default eight-replicate run compares all six optimizers with both uniform baselines. The upper panels show the cost of committing at each budget and the cost of the traffic spent getting there.

![Stationary bandit comparison showing recommendation gap, cumulative pseudo-regret, near-optimal recommendations, and arms sampled](docs/charts/bandit-stationary.png)

<details>
<summary>Sparse rewards and optimizer latency</summary>

![Bandit comparison with sparse clicks and nearly tied leading configurations](docs/charts/bandit-sparse-near-tie.png)

![Sample and update latency on the stationary task](docs/charts/bandit-stationary-latency.png)

![Sample and update latency on the sparse near-tie task](docs/charts/bandit-sparse-near-tie-latency.png)

</details>

### Additive rewards and parameter interactions

The two runs use matched reward draws and the same three policies so the effect of interactions is easier to compare. The charts use the 20-replicate structured benchmark command above.

![Additive reward comparison of round robin, plain Thompson, and factorized Thompson](docs/charts/bandit-additive.png)

![Interaction reward comparison of the same three policies](docs/charts/bandit-interaction.png)

<details>
<summary>Resource scheduling with predictive curves and a late winner</summary>

![ASHA, synchronous halving, and random full-budget search when early scores are predictive](docs/charts/halving-predictive.png)

![ASHA, synchronous halving, and random full-budget search when the best curve improves late](docs/charts/halving-late-winner.png)

</details>

To refresh these checked-in previews, add `--output-dir docs/charts` to the relevant benchmark commands above. For the stationary and sparse-near-tie previews, run `python -m evals bandit --scenario stationary --scenario sparse-near-tie --timing --output-dir docs/charts`.

## Algorithms

- **UCB1** uses bounded rewards and recommends the best observed mean.
- **Thompson sampling** uses an independent Normal–Inverse-Gamma posterior per arm. **Top-Two Thompson sampling** spends more measurements on challengers to improve best-arm identification. This implementation caps challenger redraws and reports cap hits. [Thompson sampling notes](https://www.cs.ubc.ca/labs/lci/mlrg/slides/2019_summer_6_thompson_sampling.pdf), [Top-Two Thompson sampling paper](https://arxiv.org/pdf/1602.08448)
- **Factorized Thompson sampling** shares each reward across the chosen parameter values. It works best when their effects are nearly additive. It and **Population Based Search** accept a complete Cartesian grid in any row order.
- **Population Based Search** scores fixed configurations and perturbs successful ones. Random restarts give replacements a way to reach parameter values missing from the population. The cited training method also transfers model weights. [Population Based Training paper](https://arxiv.org/pdf/1711.09846)
- **Asynchronous Successive Halving** retains completed rung scores and promotes candidates eligible for more resource. The last rung reaches the requested resource cap even when that cap is between two geometric steps. [ASHA paper](https://arxiv.org/pdf/1810.05934)

## Research ideas

- [CMA-ES with margin](https://arxiv.org/pdf/2305.00849v1)
- [Streaming Sparse Gaussian Process Approximations](https://proceedings.neurips.cc/paper_files/paper/2017/file/f31b20466ae89669f9741e047487eb37-Paper.pdf)
- [Limited-Memory Matrix Adaptation for Large Scale Black-box Optimization](https://arxiv.org/pdf/1705.06693)
- [Illuminating search spaces by mapping elites](https://arxiv.org/pdf/1504.04909)
