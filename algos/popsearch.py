from collections import Counter
from dataclasses import dataclass
from typing import Literal

import numpy as np

from algos._grid import CartesianGrid
from algos.base_opt import BaseOpt


@dataclass
class Member:
    member_id: int
    num_obs: int = 0
    sum_rewards: float = 0.0

    @property
    def mean_reward(self) -> float:
        return self.sum_rewards / self.num_obs if self.num_obs else 0.0

    def update(self, reward: float) -> None:
        self.num_obs += 1
        self.sum_rewards += reward

    def is_ready(self, ready_at: int) -> bool:
        return self.num_obs >= ready_at


class Population:
    def __init__(self, member_ids, ready_at: int, rng: np.random.Generator):
        self.members = [Member(int(arm)) for arm in member_ids]
        self.ready_at = ready_at
        self.rng = rng
        self._positions = {member.member_id: idx for idx, member in enumerate(self.members)}

    def __getitem__(self, arm: int) -> Member | None:
        position = self._positions.get(arm)
        return None if position is None else self.members[position]

    def replace(self, old_arm: int, new_arm: int) -> None:
        position = self._positions.pop(old_arm)
        self.members[position] = Member(new_arm)
        self._positions[new_arm] = position

    def select_member(self, strategy: Literal["random", "ucb1"] = "random") -> Member:
        if strategy == "random":
            return self.members[self.rng.integers(len(self.members))]
        if strategy == "ucb1":
            unexplored = [member for member in self.members if not member.num_obs]
            if unexplored:
                return unexplored[self.rng.integers(len(unexplored))]
            total = sum(member.num_obs for member in self.members)
            return max(self.members, key=lambda member: member.mean_reward + np.sqrt(2 * np.log(total) / member.num_obs))
        raise ValueError("Invalid member selection strategy")

    def ranked_ready_members(self) -> list[Member]:
        return sorted(
            (member for member in self.members if member.is_ready(self.ready_at)),
            key=lambda member: (member.mean_reward, member.member_id),
        )

    def best_member(self) -> Member:
        ready = self.ranked_ready_members()
        if ready:
            return ready[-1]
        observed = [member for member in self.members if member.num_obs]
        return max(observed, key=lambda member: member.mean_reward) if observed else self.members[0]


class PopulationBasedSearch(BaseOpt):
    """Score fixed configurations and occasionally replace weaker population members."""

    def __init__(self, all_combinations: np.ndarray, **kwargs):
        super().__init__(all_combinations, rng=kwargs.get("rng"))
        self.population_size = kwargs.get("population_size", min(100, self.num_arms))
        self.frac_elites = kwargs.get("frac_elites", 0.2)
        self.ready_at = kwargs.get("ready_at", 150)
        self.restart_probability = kwargs.get("restart_probability", 0.1)
        if not 1 <= self.population_size <= self.num_arms:
            raise ValueError("population_size must be between one and the number of arms")
        if self.ready_at < 1 or not 0 < self.frac_elites <= 1 or not 0 <= self.restart_probability <= 1:
            raise ValueError("ready_at must be positive and fractions must be in their probability ranges")

        self.param_values = kwargs["param_values"]
        self.grid = CartesianGrid(all_combinations, self.param_values)
        initial_arms = self.rng.choice(self.num_arms, self.population_size, replace=False)
        self.population = Population(initial_arms, self.ready_at, self.rng)

    def sample(self) -> tuple[int, np.ndarray]:
        arm = self.population.select_member().member_id
        return arm, self.all_combinations[arm]

    def update(self, combination_idx: int, reward: float) -> None:
        member = self.population[combination_idx]
        if member is None:
            return
        member.update(reward)
        if not member.is_ready(self.ready_at) or self.population_size == self.num_arms:
            return

        ready = self.population.ranked_ready_members()
        if len(ready) < max(2, self.population_size // 2):
            return
        elite_count = max(1, int(self.frac_elites * self.population_size))
        elite_count = min(elite_count, len(ready) // 2)
        if member in ready[:elite_count]:
            arm = self._explore(ready, elite_count)
            if self.population[arm] is None:
                self.population.replace(combination_idx, arm)

    def _explore(self, ready: list[Member], elite_count: int) -> int:
        if self.rng.random() < self.restart_probability:
            return int(self.rng.integers(self.num_arms))

        donor = ready[-self.rng.integers(1, elite_count + 1)]
        coordinates = list(self.grid.coordinates(donor.member_id))
        pool_size = max(1, int(0.8 * self.population_size))
        pool = [self.grid.coordinates(member.member_id) for member in ready[-pool_size:]]
        for axis, values in enumerate(zip(*pool)):
            if self.rng.random() < 0.5:
                counts = Counter(values)
                weights = np.array(list(counts.values()), dtype=float)
                coordinates[axis] = self.rng.choice(list(counts), p=weights / weights.sum())
        return self.grid.arm(coordinates)

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        arm = self.population.best_member().member_id
        return arm, self.all_combinations[arm]

    def debug_internal_state(self) -> None:
        for member in self.population.members:
            print(member)
