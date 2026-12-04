import numpy as np

from algos.base_opt import BaseOpt


class TopTwoThompsonSampler(BaseOpt):
    """Top-two Thompson sampling with a bounded challenger search."""

    def __init__(
        self,
        sampler: type[BaseOpt],
        all_combinations: np.ndarray,
        *,
        beta: float = 0.5,
        max_resamples: int = 100,
        rng: np.random.Generator | None = None,
        **kwargs,
    ):
        super().__init__(all_combinations, rng=rng)
        if not 0 <= beta <= 1 or max_resamples < 1:
            raise ValueError("beta must be in [0, 1] and max_resamples must be positive")
        self.beta = beta
        self.max_resamples = max_resamples
        self.cap_hits = 0
        self.sampler = sampler(all_combinations, rng=self.rng, **kwargs)

    def sample(self) -> tuple[int, np.ndarray]:
        first = self.sampler.sample()
        if self.num_arms == 1 or self.rng.random() < self.beta:
            return first
        for _ in range(self.max_resamples):
            challenger = self.sampler.sample()
            if challenger[0] != first[0]:
                return challenger
        self.cap_hits += 1
        return first

    def update(self, combination_idx: int, reward: float) -> None:
        self.sampler.update(combination_idx, reward)

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        return self.sampler.best_known_combination()
