"""P09 - Hidden Markov Model (Sunnaker et al. 2013).  Two states A/B, switch probability theta in both
directions, each state measured correctly with probability c=0.8 (c is not given in the paper), T=20.
theta ~ U(0,1).  Summary = number of switches in the measured sequence (insufficient, as in the paper).
Exact posterior: forward algorithm on a grid."""

import numpy as np

from abc_si.base import Problem

T, C = 20, 0.8


def exact_posterior_grid(obs, grid):
    emit = lambda o: np.array([C if s == o else 1 - C for s in (0, 1)])
    alpha = np.tile(np.array([0.5, 0.5]) * emit(obs[0]), (len(grid), 1))
    logs = np.zeros(len(grid))
    for o in obs[1:]:
        e = emit(o)
        a0 = (alpha[:, 0] * (1 - grid) + alpha[:, 1] * grid) * e[0]
        a1 = (alpha[:, 0] * grid + alpha[:, 1] * (1 - grid)) * e[1]
        alpha = np.column_stack([a0, a1])
        s = alpha.sum(axis=1)
        alpha /= s[:, None]
        logs += np.log(s)
    return logs + np.log(alpha.sum(axis=1))


class HMM(Problem):
    name = "P09_HMM"
    param_names = ["theta"]
    box = np.array([[0.0, 1.0]])
    region_quantile = 0.6

    def sample_prior(self, n, rng):
        return rng.random((n, 1))

    def sample_noise(self, n, rng):
        return rng.random((n, 1 + (T - 1) + T))     # initial state, flips, measurement errors

    def apply_noise(self, core, noise):
        s0 = (noise[:, :1] < 0.5).astype(np.int8)
        flips = noise[:, 1:T] < core
        states = (s0 + np.cumsum(flips, axis=1, dtype=np.int8)) % 2
        s0_b = np.broadcast_to(s0, (len(states), 1))
        states = np.concatenate([s0_b, states], axis=1)
        wrong = noise[:, T:] >= C
        return (states ^ wrong).astype(float)

    def summary(self, x):
        x = np.asarray(x)
        return (x[:, 1:] != x[:, :-1]).sum(axis=1, keepdims=True).astype(float)

    def reference(self, x_obs, n, rng):
        grid = np.linspace(0.0005, 0.9995, 2000)
        lp = exact_posterior_grid(np.asarray(x_obs).astype(int), grid)
        p = np.exp(lp - lp.max())
        idx = rng.choice(len(grid), size=n, p=p / p.sum())
        return (grid[idx] + (rng.random(n) - 0.5) * (grid[1] - grid[0]))[:, None].clip(0, 1)


def make_problem():
    return HMM()
