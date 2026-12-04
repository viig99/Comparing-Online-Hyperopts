import numpy as np


def draw_means(rng, mean, precision, shape, scale):
    """Draw directly from the Student-t marginal of the NIG mean."""
    return mean + np.sqrt(scale / (precision * shape)) * rng.standard_t(2 * shape)


def update_posterior(mean, precision, shape, scale, reward):
    next_precision = precision + 1
    residual = reward - mean
    return (
        mean + residual / next_precision,
        next_precision,
        shape + 0.5,
        scale + 0.5 * residual**2 * precision / next_precision,
    )
