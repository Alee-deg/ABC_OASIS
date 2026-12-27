"""P03 - Gaussian mean & variance.  y_i ~ N(mu, sigma^2), i=1..30; mu~U(-3,3), sigma~U(0.2,3);
summary = (sample mean, sample sd) (sufficient).  Exact posterior on a 2-D grid."""

import numpy as np

from abc_si.base import Problem, grid_posterior_samples

N_OBS = 30


class Gaussian_Mean_Variance(Problem):
    name = "P03_Gaussian_Mean_Variance"
    param_names = ["mu", "sigma"]
    box = np.array([[-3.0, 3.0], [0.2, 3.0]])
    region_quantile = 0.2

    def sample_prior(self, n, rng):
        return self.box[:, 0] + rng.random((n, 2)) * (self.box[:, 1] - self.box[:, 0])

    def sample_noise(self, n, rng):
        return rng.standard_normal((n, N_OBS))

    def apply_noise(self, core, noise):
        return core[:, :1] + core[:, 1:2] * noise

    def summary(self, x):
        x = np.asarray(x, float)
        return np.column_stack([x.mean(axis=1), x.std(axis=1)])

    def reference(self, x_obs, n, rng):
        ybar, s2 = float(np.mean(x_obs)), float(np.var(x_obs))
        mu = np.linspace(*self.box[0], 301)
        sg = np.linspace(*self.box[1], 301)
        M, S = np.meshgrid(mu, sg, indexing="ij")
        logp = -N_OBS * np.log(S) - N_OBS * (s2 + (ybar - M) ** 2) / (2 * S**2)
        return grid_posterior_samples(logp, (mu, sg), n, rng)


def make_problem():
    return Gaussian_Mean_Variance()
