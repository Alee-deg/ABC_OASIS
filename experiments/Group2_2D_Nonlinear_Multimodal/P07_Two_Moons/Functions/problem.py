"""P07 - Two Moons (sbibm).  theta ~ U(-1,1)^2;
x = [r cos(a)+0.25, r sin(a)] + [-|th1+th2|/sqrt2, (-th1+th2)/sqrt2],  a~U(-pi/2,pi/2), r~N(0.1, 0.01^2).

Reference posterior (Greenberg et al. 2019, Appendix A.2): draw moon noise p = (r cos a + 0.25, r sin a),
require p_1 >= x_1, pick branch sign in {-1, +1} uniformly, and invert the piecewise orthogonal map
(unit Jacobian on each branch), discarding proposals outside [-1, 1]^2."""

import numpy as np

from abc_si.base import Problem


class Two_Moons(Problem):
    name = "P07_Two_Moons"
    param_names = ["theta1", "theta2"]
    box = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    region_quantile = 0.15

    def sample_prior(self, n, rng):
        return rng.uniform(-1.0, 1.0, size=(n, 2))

    def sample_noise(self, n, rng):
        return np.column_stack([rng.uniform(-np.pi / 2, np.pi / 2, n), rng.normal(0.1, 0.01, n)])

    def apply_noise(self, core, noise):
        a, r = noise[:, 0], noise[:, 1]
        x1 = r * np.cos(a) + 0.25 - np.abs(core[:, 0] + core[:, 1]) / np.sqrt(2)
        x2 = r * np.sin(a) + (-core[:, 0] + core[:, 1]) / np.sqrt(2)
        return np.column_stack([x1, x2])

    def reference(self, x_obs, n, rng):
        out, got = [], 0
        for _ in range(50):
            M = 200_000
            a = rng.uniform(-np.pi / 2, np.pi / 2, M)
            r = rng.normal(0.1, 0.01, M)
            p, q = r * np.cos(a) + 0.25, r * np.sin(a)
            ok = p >= x_obs[0]
            p, q = p[ok], q[ok]
            sgn = rng.choice([-1.0, 1.0], size=len(p))
            s = sgn * np.sqrt(2) * (p - x_obs[0])
            t = np.sqrt(2) * (x_obs[1] - q)
            th = np.column_stack([(s - t) / 2, (s + t) / 2])
            th = th[self.in_box(th)]
            out.append(th)
            got += len(th)
            if got >= n:
                break
        return np.vstack(out)[:n]


def make_problem():
    return Two_Moons()
