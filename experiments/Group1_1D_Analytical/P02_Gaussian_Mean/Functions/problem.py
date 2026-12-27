"""P02 - Gaussian mean.  y_1..y_10 ~ N(theta, 1), theta ~ N(0, 2^2); summary = sample mean (sufficient).
Exact posterior is Gaussian."""

import numpy as np

from abc_si.base import Problem

N_OBS, SIGMA, PRIOR_SD = 10, 1.0, 2.0


class Gaussian_Mean(Problem):
    name = "P02_Gaussian_Mean"
    param_names = ["mu"]
    box = np.array([[-3.5 * PRIOR_SD, 3.5 * PRIOR_SD]])
    bounded_prior = False
    region_quantile = 0.3

    def sample_prior(self, n, rng):
        return PRIOR_SD * rng.standard_normal((n, 1))

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, N_OBS))

    def apply_noise(self, core, noise):
        return core + SIGMA * noise

    def summary(self, x):
        return np.asarray(x, float).mean(axis=1, keepdims=True)

    def reference(self, x_obs, n, rng):
        prec = 1.0 / PRIOR_SD**2 + N_OBS / SIGMA**2
        mean = (np.sum(x_obs) / SIGMA**2) / prec
        return mean + rng.standard_normal((n, 1)) / np.sqrt(prec)


def make_problem():
    return Gaussian_Mean()
