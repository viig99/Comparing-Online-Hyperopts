import numpy as np

from algos._grid import CartesianGrid
from algos._nig import draw_means, update_posterior
from algos.base_opt import BaseOpt


class FactorizedThompsonSampler(BaseOpt):
    """Independent NIG posteriors for each parameter value.

    Each chosen value receives the full reward. This shares observations across
    configurations and works best when the effects of parameter values are nearly
    additive. Interactions can make a combination of good marginal values poor.
    """

    def __init__(self, all_combinations: np.ndarray, **kwargs):
        super().__init__(all_combinations, rng=kwargs.get("rng"))
        self.param_values = kwargs["param_values"]
        self.grid = CartesianGrid(all_combinations, self.param_values)
        self.n_params = len(self.grid.shape)

        size = sum(self.grid.shape)
        self._offsets = np.cumsum((0, *self.grid.shape))
        splits = self._offsets[1:-1]
        self._means = np.zeros(size)
        self._precisions = np.ones(size)
        self._shapes = np.ones(size)
        self._scales = np.ones(size)
        self.mu0 = np.split(self._means, splits)
        self.lambda_ = np.split(self._precisions, splits)
        self.alpha = np.split(self._shapes, splits)
        self.beta = np.split(self._scales, splits)

    def sample(self) -> tuple[int, np.ndarray]:
        draws = draw_means(self.rng, self._means, self._precisions, self._shapes, self._scales)
        coordinates = [np.argmax(draws[start:stop]) for start, stop in zip(self._offsets, self._offsets[1:])]
        arm = self.grid.arm(coordinates)
        return arm, self.all_combinations[arm]

    def update(self, combination_idx: int, reward: float) -> None:
        for axis, value in enumerate(self.grid.coordinates(combination_idx)):
            mean, precision, shape, scale = update_posterior(
                self.mu0[axis][value], self.lambda_[axis][value],
                self.alpha[axis][value], self.beta[axis][value], reward,
            )
            self.mu0[axis][value] = mean
            self.lambda_[axis][value] = precision
            self.alpha[axis][value] = shape
            self.beta[axis][value] = scale

    def best_known_combination(self) -> tuple[int, np.ndarray]:
        arm = self.grid.arm([np.argmax(means) for means in self.mu0])
        return arm, self.all_combinations[arm]
