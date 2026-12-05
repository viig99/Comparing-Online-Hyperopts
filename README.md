# Comparing online hyperparameter optimizers

How many samples does an optimizer need to find the configuration with the highest expected reward? The bandit suite repeats this experiment with different seeds. The halving suite asks the same question with a training budget instead of a sample count.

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

Each command writes one best-arm chart per scenario to `eval-results/`. Use `--format svg` for vector charts, `--output-dir PATH` to change the output directory, and `--no-charts --json PATH` for raw results alone. `python test.py` also runs the bandit suite. Use `python -m evals --help` for all options.

### Reading the charts

A point at **75% after 1,000 samples** means the algorithm recommended the true best arm in three out of four runs at that budget. A sample is one impression, including impressions with no click. The simulator knows each arm's expected reward and credits any arm tied for the highest value.

Compare algorithms vertically for a fixed budget, or look for which one reaches a given success rate with fewer samples. Each point scores the current recommendation, so a curve can fall if the algorithm changes its recommendation. The legend gives the exact success count at the largest budget.

The halving charts use training resource units on the horizontal axis. The winner is the arm with the highest reward at full training budget. Runs without a recommendation yet count toward the denominator.

For additional metrics, add `--diagnostics` for separate reward-gap and cost plots, or `--timing` for bandit latency. The JSON export also includes near-optimal results using `--epsilon`, cumulative pseudo-regret, and arm coverage. Reuse the seed and NumPy version to replay the reward and policy traces.

### Scenarios and policies

The bandit simulator models each impression as no click, a click at rank one, or a click at rank two. Rewards are `0`, `1`, or `0.5`, with known arm means. Each policy sees the same seeded scenario and per-impression random draws and has its own seeded RNG. Every checkpoint comes from a single run through the largest requested budget. Uniform random and balanced round-robin allocation provide baselines.

- **Stationary** has independent arm means and a clearly better arm. **Sparse near tie** has fewer clicks and two nearly equal best arms.
- **Additive** and **interaction** use a 64-arm Cartesian grid. The former rewards pooling information across parameter values. The latter can favor a combination whose individual values look weaker in isolation.
- The bandit suite uses ASHA as a stationary elimination heuristic with mean scores at rungs of 4, 16, and 64 observations. Population search uses 16 members and waits for 20 observations before a member is eligible for replacement.
- The resource suite uses rungs at 2, 8, and 32 units and matches schedulers on completed resource units. **Predictive** learning curves make early scores informative. **Late winner** gives the final optimum a weak start. A single scheduler coordinates heterogeneous workers, with one unit in flight per arm.

## Example results

### One clearly better arm

This example compares all six optimizers and two baselines over 32 runs each.

![Percentage of runs recommending the best arm as the sample budget increases from 100 to 5,000](docs/charts/bandit-stationary.png)

At 2,500 samples, plain Thompson recommended the best arm in 30 of 32 runs. Round robin, which gives each arm an equal turn, found it in 18 of 32.

<details>
<summary>Sparse rewards and optimizer latency</summary>

![Best-arm success rate with sparse clicks and two nearly tied leading configurations](docs/charts/bandit-sparse-near-tie.png)

![Sample and update latency on the stationary task](docs/charts/bandit-stationary-latency.png)

![Sample and update latency on the sparse near-tie task](docs/charts/bandit-sparse-near-tie-latency.png)

</details>

### Additive rewards and parameter interactions

The two scenarios use matched reward draws and the same three policies. Each chart shows 20 runs per policy.

![Additive reward comparison of round robin, plain Thompson, and factorized Thompson](docs/charts/bandit-additive.png)

![Interaction reward comparison of the same three policies](docs/charts/bandit-interaction.png)

<details>
<summary>Resource scheduling with predictive curves and a late winner</summary>

![ASHA, synchronous halving, and random full-budget search when early scores are predictive](docs/charts/halving-predictive.png)

![ASHA, synchronous halving, and random full-budget search when the best curve improves late](docs/charts/halving-late-winner.png)

</details>

<details>
<summary>Reproduce the README charts</summary>

```bash
python -m evals bandit --scenario stationary --scenario sparse-near-tie \
  --budgets 100 250 500 1000 2500 5000 --repeats 32 --timing --output-dir docs/charts
python -m evals bandit --scenario additive --scenario interaction \
  --policy round-robin --policy thompson --policy factorized \
  --budgets 250 1000 2500 10000 --repeats 20 --seed 42 --output-dir docs/charts
python -m evals halving --workers 4 --repeats 32 --output-dir docs/charts
```

</details>

### Recovering arms that halving pruned early

The original policies are available for comparison. On stationary click feedback, `asha-longer` waits for 16 samples per arm before the first cut and can spend up to 256 on a finalist. `asha-thompson` keeps the original 4, 16, and 64-sample rounds. It updates a Thompson posterior throughout the bracket, then continues sampling from that posterior across all arms, including arms that were pruned.

![Best-arm success for original ASHA, longer ASHA, ASHA with a Thompson continuation, and plain Thompson](docs/charts/halving-recovery/bandit-stationary.png)

At 5,000 samples in the clear-winner case, original ASHA found the winner in 28 of 64 runs. Longer rounds reached 54 of 64. ASHA with Thompson continuation and plain Thompson each reached 63 of 64. The [sparse near-tie chart](docs/charts/halving-recovery/bandit-sparse-near-tie.png) shows how much harder exact identification is when clicks are rare and the reward gap is small.

In the training suite, `asha-resume` and `sync-halving-resume` use leftover budget to resume a seeded random order of pruned trials from their previous checkpoint. A resumed trial is compared with other finalists at full training budget.

![Best-arm success for ordinary and resumed halving when the winner starts weak](docs/charts/halving-recovery/halving-late-winner.png)

At a budget of 512 units, resuming recovered the late winner in 19 of 64 ASHA runs and 20 of 64 synchronous-halving runs. The original schedulers found it in zero runs, and full-budget random search found it in 32. With [predictive early scores](docs/charts/halving-recovery/halving-predictive.png), both ordinary halving policies found the winner in all 64 runs while typically using about a third of the 512-unit cap. Resuming spent the rest of that budget and reached the same result.

<details>
<summary>Reproduce the halving comparisons</summary>

```bash
python -m evals bandit --scenario stationary --scenario sparse-near-tie \
  --policy asha --policy asha-longer --policy asha-thompson --policy thompson \
  --budgets 500 1000 2500 5000 10000 --repeats 64 --seed 57 \
  --output-dir docs/charts/halving-recovery --json eval-results/asha-clicks.json
python -m evals halving --policy asha --policy asha-resume --policy sync-halving \
  --policy sync-halving-resume --policy random-full --workers 4 \
  --budgets 64 128 256 512 --repeats 64 --seed 57 \
  --output-dir docs/charts/halving-recovery --json eval-results/halving-recovery.json
```

</details>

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
