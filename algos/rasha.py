from bisect import insort
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from algos.base_opt import BaseOpt
from algos.thompson_sampler import NormalInverseGammaThompsonSampler


@dataclass
class CandidateStats:
    n: int = 0
    total_reward: float = 0.0
    latest_reward: float = 0.0

    def update(self, reward: float) -> None:
        self.n += 1
        self.total_reward += reward
        self.latest_reward = reward

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.n


class Level:
    def __init__(self, max_resource: int) -> None:
        self.max_resource = max_resource
        self.ready: deque[int] = deque()
        self.completed_scores: dict[int, float] = {}
        self._ranked: list[tuple[float, int]] = []
        self._promoted: set[int] = set()
        self._eligible: deque[int] = deque()
        self._scores_changed = False

    def complete(self, arm: int, score: float) -> None:
        self.completed_scores[arm] = score
        insort(self._ranked, (-score, arm))
        self._scores_changed = True

    def take_promotion(self, reduction_factor: int) -> int | None:
        if self._scores_changed:
            cutoff = len(self._ranked) // reduction_factor
            self._eligible = deque(
                arm for _, arm in self._ranked[:cutoff] if arm not in self._promoted
            )
            self._scores_changed = False
        if not self._eligible:
            return None
        arm = self._eligible.popleft()
        self._promoted.add(arm)
        return arm

    def best(self) -> int | None:
        return self._ranked[0][1] if self._ranked else None


class LevelPromoter:
    """Promotion-based ASHA scheduler with one pending resource unit per arm."""

    def __init__(
        self,
        min_resource: int,
        max_resource: int,
        reduction_factor: int,
        early_stopping: int,
        num_combinations: int,
        max_finished_candidates: int | None = None,
        *,
        rng: np.random.Generator | None = None,
        score_mode: Literal["mean", "latest"] = "mean",
    ) -> None:
        if not 0 < min_resource <= max_resource or reduction_factor < 2 or early_stopping < 0:
            raise ValueError("invalid resource limits, reduction factor, or early stopping rate")
        initial_resource = min_resource * reduction_factor**early_stopping
        if initial_resource > max_resource:
            raise ValueError("the first rung cannot exceed max_resource")
        if max_finished_candidates is not None and max_finished_candidates < 1:
            raise ValueError("max_finished_candidates must be positive")
        if score_mode not in ("mean", "latest"):
            raise ValueError("score_mode must be mean or latest")

        self.resource_per_level = [initial_resource]
        while self.resource_per_level[-1] < max_resource:
            self.resource_per_level.append(min(self.resource_per_level[-1] * reduction_factor, max_resource))
        self.levels = [Level(resource) for resource in self.resource_per_level]
        self.reduction_factor = reduction_factor
        self.max_finished_candidates = max_finished_candidates
        self.score_mode = score_mode
        self.current_levels = np.full(num_combinations, -1, dtype=int)
        self._stats: dict[int, CandidateStats] = {}
        self._pending: set[int] = set()
        rng = np.random.default_rng() if rng is None else rng
        self._unstarted = deque(map(int, rng.permutation(num_combinations)))
        self.is_done = False

    def _reserve(self, arm: int) -> int:
        self._pending.add(arm)
        return arm

    def sample(self) -> int | None:
        """Reserve an arm or return None when waiting for feedback or exhausted."""
        if self.is_done:
            return None
        if self.max_finished_candidates is not None:
            if len(self.levels[-1].completed_scores) >= self.max_finished_candidates:
                self.is_done = not self._pending
                return None

        for level_idx in range(len(self.levels) - 1, -1, -1):
            level = self.levels[level_idx]
            if level.ready:
                return self._reserve(level.ready.popleft())
            if level_idx:
                arm = self.levels[level_idx - 1].take_promotion(self.reduction_factor)
                if arm is not None:
                    self.current_levels[arm] = level_idx
                    return self._reserve(arm)

        if self._unstarted:
            arm = self._unstarted.popleft()
            self._stats[arm] = CandidateStats()
            self.current_levels[arm] = 0
            return self._reserve(arm)

        self.is_done = not self._pending
        return None

    def update(self, combination_idx: int, reward: float) -> None:
        if combination_idx not in self._pending:
            raise ValueError(f"arm {combination_idx} has no pending evaluation")
        self._pending.remove(combination_idx)
        level = self.levels[self.current_levels[combination_idx]]
        stats = self._stats[combination_idx]
        stats.update(reward)
        if stats.n == level.max_resource:
            level.complete(combination_idx, self._score(stats))
        else:
            level.ready.append(combination_idx)

    def _score(self, stats: CandidateStats) -> float:
        return stats.latest_reward if self.score_mode == "latest" else stats.mean_reward

    def is_done_processing(self) -> bool:
        return self.is_done

    def recommendation(self) -> tuple[int | None, int]:
        for level in reversed(self.levels):
            arm = level.best()
            if arm is not None:
                return arm, level.max_resource

        observed = (arm for arm, stats in self._stats.items() if stats.n)
        arm = max(observed, key=lambda arm: self._score(self._stats[arm]), default=None)
        return (None, 0) if arm is None else (arm, self._stats[arm].n)


class RandomAsynchronousSuccessiveHalvingAlgorithm(BaseOpt):
    """ASHA with an optional Thompson phase for ongoing stationary feedback."""

    def __init__(self, all_combinations: np.ndarray, **kwargs) -> None:
        super().__init__(all_combinations, rng=kwargs.get("rng"))
        self.reduction_factor = kwargs.get("reduction_factor", 4)
        self.min_resource_r = kwargs.get("min_resource_r", 4)
        self.max_resource_r = kwargs.get("max_resource_r", 2048)
        self.early_stopping_rate = kwargs.get("early_stopping_rate", 0)
        self.promoter = LevelPromoter(
            min_resource=self.min_resource_r,
            max_resource=self.max_resource_r,
            reduction_factor=self.reduction_factor,
            early_stopping=self.early_stopping_rate,
            num_combinations=self.num_arms,
            rng=self.rng,
            score_mode=kwargs.get("score_mode", "mean"),
        )
        self.cached_best = None
        self._continuation = None
        if kwargs.get("continue_with_thompson", False):
            self._continuation = NormalInverseGammaThompsonSampler(all_combinations, rng=self.rng)

    def sample(self) -> tuple[int, np.ndarray]:
        arm = self.promoter.sample()
        if arm is not None:
            return arm, self.all_combinations[arm]
        if not self.promoter.is_done_processing():
            raise RuntimeError("all available work is pending feedback")
        if self._continuation is not None:
            return self._continuation.sample()
        if self.cached_best is None:
            self.cached_best = self.best_known_combination()
        return self.cached_best

    def update(self, combination_idx: int, reward: float) -> None:
        if not self.promoter.is_done_processing():
            self.promoter.update(combination_idx, reward)
        if self._continuation is not None:
            self._continuation.update(combination_idx, reward)

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        if self._continuation is not None and self.promoter.is_done_processing():
            return self._continuation.best_known_combination()
        arm, _ = self.promoter.recommendation()
        if arm is None:
            arm = 0
        return arm, self.all_combinations[arm]
