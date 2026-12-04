from math import prod

import numpy as np


class CartesianGrid:
    """Translate between Cartesian coordinates and arm IDs in the supplied row order."""

    def __init__(self, combinations, param_values):
        self.shape = tuple(map(len, param_values))
        if len(self.shape) != combinations.shape[1] or prod(self.shape) != len(combinations):
            raise ValueError("combinations must cover the full Cartesian grid of param_values")
        cells = np.zeros(len(combinations), dtype=np.intp)
        for values, column in zip(param_values, combinations.T):
            represented_values = np.asarray(values, dtype=column.dtype)
            coordinates = {value: idx for idx, value in enumerate(represented_values)}
            if len(coordinates) != len(values):
                raise ValueError("Cartesian parameter values must be unique within each dimension")
            try:
                cells *= len(values)
                cells += np.fromiter(map(coordinates.__getitem__, column), dtype=np.intp, count=len(cells))
            except KeyError as error:
                raise ValueError(f"value {error.args[0]!r} is outside the Cartesian grid") from error
        if np.unique(cells).size != len(cells):
            raise ValueError("combinations must cover every Cartesian grid cell exactly once")

        self._arm_to_cell = None
        self._cell_to_arm = None
        indices = np.arange(len(cells))
        if not np.array_equal(cells, indices):
            self._arm_to_cell = cells
            self._cell_to_arm = np.empty_like(cells)
            self._cell_to_arm[cells] = indices

    def coordinates(self, arm: int) -> tuple[int, ...]:
        cell = arm if self._arm_to_cell is None else self._arm_to_cell[arm]
        return np.unravel_index(cell, self.shape)

    def arm(self, coordinates) -> int:
        cell = np.ravel_multi_index(coordinates, self.shape)
        return int(cell if self._cell_to_arm is None else self._cell_to_arm[cell])
