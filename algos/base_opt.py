import numpy as np


class BaseOpt:
    def __init__(self, all_combinations: np.ndarray, rng: np.random.Generator | None = None):
        if all_combinations.ndim != 2 or not len(all_combinations):
            raise ValueError("all_combinations must be a nonempty two-dimensional array")
        self.all_combinations = all_combinations
        self.num_arms = len(all_combinations)
        self.rng = np.random.default_rng() if rng is None else rng

    def sample(self) -> tuple[int, np.ndarray]:
        raise NotImplementedError

    def update(self, combination_idx: int, reward: float) -> None:
        raise NotImplementedError

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        raise NotImplementedError
