import numpy as np

from algos.base_opt import BaseOpt


class UCB1Sampler(BaseOpt):
    def __init__(self, all_combinations: np.ndarray, **kwargs):
        super().__init__(all_combinations, rng=kwargs.get("rng"))
        self.reward_totals = np.zeros(self.num_arms)
        self.trials = np.zeros(self.num_arms, dtype=np.int64)

    def sample(self) -> tuple[int, np.ndarray]:
        """Choose an unobserved arm or the observed arm with the highest UCB1 score."""
        never_tried = np.flatnonzero(self.trials == 0)
        if never_tried.size:
            best_idx = int(self.rng.choice(never_tried))
        else:
            scores = self.reward_totals / self.trials + np.sqrt(2 * np.log(self.trials.sum()) / self.trials)
            best_idx = int(np.argmax(scores))
        return best_idx, self.all_combinations[best_idx]

    def update(self, combination_idx: int, reward: float) -> None:
        self.reward_totals[combination_idx] += reward
        self.trials[combination_idx] += 1

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        observed = np.flatnonzero(self.trials)
        best_idx = 0
        if observed.size:
            means = self.reward_totals[observed] / self.trials[observed]
            best_idx = int(observed[np.argmax(means)])
        return best_idx, self.all_combinations[best_idx]
