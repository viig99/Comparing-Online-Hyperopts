import numpy as np

from algos._nig import draw_means, update_posterior
from algos.base_opt import BaseOpt
from algos.ttts import TopTwoThompsonSampler


class NormalInverseGammaThompsonSampler(BaseOpt):
    """Thompson sampling with an independent Normal-Inverse-Gamma prior per arm."""

    def __init__(self, all_combinations: np.ndarray, **kwargs):
        super().__init__(all_combinations, rng=kwargs.get("rng"))
        self.mu0 = np.zeros(self.num_arms)
        self.lambda_ = np.ones(self.num_arms)
        self.alpha = np.ones(self.num_arms)
        self.beta = np.ones(self.num_arms)

    def sample(self) -> tuple[int, np.ndarray]:
        sampled_means = draw_means(self.rng, self.mu0, self.lambda_, self.alpha, self.beta)
        arm = int(np.argmax(sampled_means))
        return arm, self.all_combinations[arm]

    def update(self, combination_idx: int, reward: float) -> None:
        arm = combination_idx
        self.mu0[arm], self.lambda_[arm], self.alpha[arm], self.beta[arm] = update_posterior(
            self.mu0[arm], self.lambda_[arm], self.alpha[arm], self.beta[arm], reward,
        )

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        arm = int(np.argmax(self.mu0))
        return arm, self.all_combinations[arm]


class TopTwoNormalInverseGammaThompsonSampler(TopTwoThompsonSampler):
    def __init__(self, all_combinations: np.ndarray, **kwargs):
        super().__init__(NormalInverseGammaThompsonSampler, all_combinations, **kwargs)
