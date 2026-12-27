"""P05 - Gaussian Linear Uniform (sbibm).  theta ~ U(-1,1)^10; x|theta ~ N(theta, 0.1 I_10).
Exact posterior: N(x, 0.1 I) truncated to the box."""

import numpy as np
from scipy.stats import truncnorm

from abc_si.base import Problem

D, VAR = 10, 0.1


class Gaussian_Linear_Uniform(Problem):
    name = "P05_Gaussian_Linear_Uniform"
    param_names = [f"theta{i + 1}" for i in range(D)]
    box = np.tile(np.array([[-1.0, 1.0]]), (D, 1))
    region_quantile = 0.3

    def sample_prior(self, n, rng):
        return rng.uniform(-1.0, 1.0, size=(n, D))

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, D))

    def apply_noise(self, core, noise):
        return core + np.sqrt(VAR) * noise

    def reference(self, x_obs, n, rng):
        sd = np.sqrt(VAR)
        x = np.asarray(x_obs, dtype=float)
        a = (-1.0 - x) / sd
        b = (1.0 - x) / sd
        return truncnorm.rvs(a, b, loc=x, scale=sd, size=(n, D), random_state=rng)


def make_problem():
    return Gaussian_Linear_Uniform()
