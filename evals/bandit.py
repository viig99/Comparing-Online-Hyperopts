from dataclasses import dataclass
from itertools import product
from time import perf_counter_ns

import numpy as np

from algos.base_opt import BaseOpt
from algos.factorized_bayesian import FactorizedThompsonSampler
from algos.popsearch import PopulationBasedSearch
from algos.rasha import RandomAsynchronousSuccessiveHalvingAlgorithm
from algos.thompson_sampler import NormalInverseGammaThompsonSampler, TopTwoNormalInverseGammaThompsonSampler
from algos.ucb1 import UCB1Sampler


SCENARIOS = ("stationary", "sparse-near-tie", "additive", "interaction")
PARAM_VALUES = (range(2), range(2), range(4), range(4))


@dataclass(frozen=True)
class ClickScenario:
    combinations: np.ndarray
    click_probability: np.ndarray
    rank_one_probability: float = 0.5

    @property
    def means(self) -> np.ndarray:
        expected_rank_reward = self.rank_one_probability + (1 - self.rank_one_probability) / 2
        return self.click_probability * expected_rank_reward

    def reward(self, arm: int, click_draw: float, rank_draw: float) -> float:
        if click_draw >= self.click_probability[arm]:
            return 0.0
        return 1.0 if rank_draw < self.rank_one_probability else 0.5


def make_scenario(name: str, rng: np.random.Generator) -> ClickScenario:
    combinations = np.array(list(product(*PARAM_VALUES)))
    size = len(combinations)
    if name == "stationary":
        means = rng.uniform(0.015, 0.08, size)
        means[rng.integers(size)] = 0.16
    elif name == "sparse-near-tie":
        means = rng.uniform(0.003, 0.016, size)
        contenders = rng.choice(size, size=2, replace=False)
        means[contenders] = [0.025, 0.023]
    else:
        coordinates = [rng.permutation(len(values))[combinations[:, axis]]
                       for axis, values in enumerate(PARAM_VALUES)]
        surfaces = {
            "additive": np.array([[0.02, 0.032], [0.065, 0.077]]),
            "interaction": np.array([[0.015, 0.102], [0.096, 0.005]]),
        }
        means = surfaces[name][coordinates[0], coordinates[1]]
        means += 0.004 * (coordinates[2] + coordinates[3])
    # With ranks one and two equally likely, a click is worth 0.75 in expectation.
    return ClickScenario(combinations, means / 0.75)


class UniformAllocation(BaseOpt):
    def __init__(self, combinations, *, rng, round_robin: bool = False):
        super().__init__(combinations, rng=rng)
        self.round_robin = round_robin
        self.order = rng.permutation(self.num_arms)
        self.pulls = 0
        self.counts = np.zeros(self.num_arms, dtype=int)
        self.totals = np.zeros(self.num_arms)

    def sample(self) -> tuple[int, np.ndarray]:
        if self.round_robin:
            arm = int(self.order[self.pulls % self.num_arms])
        else:
            arm = int(self.rng.integers(self.num_arms))
        self.pulls += 1
        return arm, self.all_combinations[arm]

    def update(self, combination_idx: int, reward: float) -> None:
        self.counts[combination_idx] += 1
        self.totals[combination_idx] += reward

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        observed = np.flatnonzero(self.counts)
        arm = int(observed[np.argmax(self.totals[observed] / self.counts[observed])])
        return arm, self.all_combinations[arm]


SHORT_ASHA = {"max_resource_r": 64}
LONGER_ASHA = {"min_resource_r": 16, "max_resource_r": 256}

POLICIES = {
    "uniform": (UniformAllocation, {}),
    "round-robin": (UniformAllocation, {"round_robin": True}),
    "ucb1": (UCB1Sampler, {}),
    "thompson": (NormalInverseGammaThompsonSampler, {}),
    "top-two": (TopTwoNormalInverseGammaThompsonSampler, {}),
    "factorized": (FactorizedThompsonSampler, {"param_values": PARAM_VALUES}),
    "population": (PopulationBasedSearch, {
        "param_values": PARAM_VALUES, "population_size": 16, "ready_at": 20,
    }),
    "asha": (RandomAsynchronousSuccessiveHalvingAlgorithm, SHORT_ASHA),
    "asha-longer": (RandomAsynchronousSuccessiveHalvingAlgorithm, LONGER_ASHA),
    "asha-thompson": (RandomAsynchronousSuccessiveHalvingAlgorithm, {
        **SHORT_ASHA, "continue_with_thompson": True,
    }),
}
DEFAULT_POLICIES = tuple(name for name in POLICIES if name not in ("asha-longer", "asha-thompson"))


def evaluate_policy(scenario, policy, draws, budgets, *, epsilon: float, timing: bool = False) -> list[dict]:
    means = scenario.means
    best_mean = max(means)
    checkpoints = set(budgets)
    observed = set()
    pseudo_regret = 0.0
    results = []
    sample_ns = []
    update_ns = []

    for step, (click_draw, rank_draw) in enumerate(draws[:budgets[-1]], start=1):
        if timing:
            started = perf_counter_ns()
        arm, _ = policy.sample()
        if timing:
            sample_ns.append(perf_counter_ns() - started)
        reward = scenario.reward(arm, click_draw, rank_draw)
        if timing:
            started = perf_counter_ns()
        policy.update(arm, reward)
        if timing:
            update_ns.append(perf_counter_ns() - started)

        observed.add(arm)
        pseudo_regret += best_mean - means[arm]
        if step not in checkpoints:
            continue
        recommended, _ = policy.best_known_combination()
        simple_regret = float(best_mean - means[recommended])
        row = {
            "budget": step,
            "recommendation": recommended,
            "simple_regret": simple_regret,
            "cumulative_pseudo_regret": float(pseudo_regret),
            "best": simple_regret <= 1e-12,
            "within_epsilon": simple_regret <= epsilon + 1e-12,
            "arms_observed": len(observed),
        }
        if hasattr(policy, "cap_hits"):
            row["ttts_cap_hits"] = policy.cap_hits
        if timing:
            row["sample_us_p50_p95_p99"] = (np.percentile(sample_ns, [50, 95, 99]) / 1000).tolist()
            row["update_us_p50_p95_p99"] = (np.percentile(update_ns, [50, 95, 99]) / 1000).tolist()
        results.append(row)
    return results


def run_bandits(scenarios, policies, budgets, *, repeats: int, seed: int, epsilon: float, timing: bool) -> list[dict]:
    results = []
    for name in scenarios:
        # Match coordinate permutations and noise across the two structured landscapes.
        scenario_id = SCENARIOS.index("additive" if name == "interaction" else name)
        for replicate in range(repeats):
            instance_seed, noise_seed, policy_seed = np.random.SeedSequence(
                [seed, scenario_id, replicate],
            ).spawn(3)
            scenario = make_scenario(name, np.random.default_rng(instance_seed))
            draws = np.random.default_rng(noise_seed).random((budgets[-1], 2))
            policy_seeds = dict(zip(POLICIES, policy_seed.spawn(len(POLICIES))))
            for policy_name in policies:
                policy_class, settings = POLICIES[policy_name]
                seed_name = "asha" if policy_name in ("asha-longer", "asha-thompson") else policy_name
                rng = np.random.default_rng(policy_seeds[seed_name])
                policy = policy_class(scenario.combinations, rng=rng, **settings)
                metrics = evaluate_policy(scenario, policy, draws, budgets, epsilon=epsilon, timing=timing)
                results.extend(
                    {"scenario": name, "replicate": replicate, "policy": policy_name, **row}
                    for row in metrics
                )
    return results
