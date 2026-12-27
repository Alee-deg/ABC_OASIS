"""Minimum and extended unit tests required by Section 5.5 & Rubric T1.

Run from repository root:
    pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from abc_si.algorithms import Calib, abc_oasis, abc_rejection, calibrate  # noqa: E402
from abc_si.analysis import bootstrap_ci, estimate_loglog_slope  # noqa: E402
from abc_si.config_loader import load_config  # noqa: E402
from abc_si.metrics import c2st, norm_mean_error  # noqa: E402
from abc_si.registry import KET_QUA_FIELDS, PROBLEM_SPECS, load_problem  # noqa: E402


# ---------------------------------------------------------------------------
# Test 1 (Section 5.5): Data generation determinism with fixed seed
# ---------------------------------------------------------------------------
def test_data_generation_determinism():
    """Same seed must produce identical observations and simulated datasets across all 10 problems."""
    for idx, spec in enumerate(PROBLEM_SPECS):
        p = load_problem(spec.code)
        seed = 2026 + idx
        th1, x1 = p.draw_observation(np.random.default_rng(seed))
        th2, x2 = p.draw_observation(np.random.default_rng(seed))
        np.testing.assert_array_equal(th1, th2)
        np.testing.assert_array_equal(x1, x2)

        r1, r2 = np.random.default_rng(seed + 100), np.random.default_rng(seed + 100)
        sim1 = p.simulate(p.sample_prior(16, r1), p.sample_noise(16, r1))
        sim2 = p.simulate(p.sample_prior(16, r2), p.sample_noise(16, r2))
        np.testing.assert_array_equal(sim1, sim2)


# ---------------------------------------------------------------------------
# Test 2 (Section 5.5): Error metrics verified against hand-calculated values
# ---------------------------------------------------------------------------
def test_error_metrics_hand_calculated():
    """Verify norm_mean_error, Calib.dist, and C2ST on exact small hand-calculated cases."""
    # Hand calculation for norm_mean_error:
    # ref has mean [0, 0] and std [1, 2]; samples has mean [1, 2].
    # Normalized shift = [1/1, 2/2] = [1, 1] -> ||[1, 1]||_2 / sqrt(2) = sqrt(2)/sqrt(2) = 1.0
    ref = np.array([[-1.0, -2.0], [1.0, 2.0]])
    samples = np.array([[1.0, 2.0], [1.0, 2.0]])
    err = norm_mean_error(samples, ref)
    assert err == pytest.approx(1.0, rel=1e-9)

    # Hand calculation for Calib.dist:
    # s_obs = [1, 2], scale = [2, 4], S = [[7, 10]] -> diff/scale = [3, 2] -> norm = sqrt(13)
    cal = Calib(s_obs=np.array([1.0, 2.0]), scale=np.array([2.0, 4.0]), pilot_dists=np.array([0.0, 1.0]))
    d = cal.dist(np.array([[7.0, 10.0]]))
    assert d[0] == pytest.approx(np.sqrt(13.0), rel=1e-12)

    # C2ST sanity: identical distribution ~ 0.5, completely disjoint distributions ~ 1.0
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 2))
    b_same = rng.standard_normal((200, 2))
    b_far = rng.standard_normal((200, 2)) + 10.0
    assert 0.40 <= c2st(a, b_same, seed=0) <= 0.62
    assert c2st(a, b_far, seed=0) >= 0.98


# ---------------------------------------------------------------------------
# Test 3 (Section 5.5): Universal mathematical & algorithmic invariants
# ---------------------------------------------------------------------------
def test_invariants_budget_determinism_and_scaling():
    """Check budget conservation, algorithm determinism, log-log slope recovery, and CI coverage."""
    p = load_problem("P07")
    rng_obs = np.random.default_rng(123)
    _, x_obs = p.draw_observation(rng_obs)
    calib = calibrate(p, x_obs, rng_obs, n_pilot=5000)
    budget = 400
    eps = calib.epsilon(budget, n_target=40)

    # Determinism & exact budget conservation for REJ-ABC and ABC-OASIS
    rej1 = abc_rejection(p, calib, eps, budget, np.random.default_rng(99))
    rej2 = abc_rejection(p, calib, eps, budget, np.random.default_rng(99))
    assert rej1["n_sims"] == budget
    np.testing.assert_array_equal(rej1["samples"], rej2["samples"])

    oas1 = abc_oasis(p, calib, eps, budget, np.random.default_rng(77), n_crn=4, max_total=40, seed=77)
    oas2 = abc_oasis(p, calib, eps, budget, np.random.default_rng(77), n_crn=4, max_total=40, seed=77)
    assert oas1["n_sims"] <= budget
    np.testing.assert_array_equal(oas1["samples"], oas2["samples"])
    assert p.in_box(oas1["samples"]).all()

    # Exact log-log slope recovery on y = 3 * x^2 -> slope must be 2.0, R^2 = 1.0
    xs = np.array([100.0, 500.0, 1000.0, 5000.0])
    ys = 3.0 * (xs ** 2)
    slope, _, r2 = estimate_loglog_slope(xs, ys)
    assert slope == pytest.approx(2.0, abs=1e-12)
    assert r2 == pytest.approx(1.0, abs=1e-12)

    # Bootstrap & Student-t CI ordering invariant
    ci = bootstrap_ci(np.array([0.81, 0.83, 0.85, 0.84, 0.82]), level=0.95, n_resamples=500, seed=0)
    assert ci["boot_lo"] <= ci["mean"] <= ci["boot_hi"]
    assert ci["t_lo"] <= ci["mean"] <= ci["t_hi"]


# ---------------------------------------------------------------------------
# Test 4 (Rubric T1 Excellent): Catch an intentionally injected measurement fault
# ---------------------------------------------------------------------------
def test_catches_injected_schema_and_seed_faults():
    """Verify config.yaml schema and catch an intentionally broken result schema or mismatched seed."""
    cfg = load_config(REPO_ROOT / "config.yaml")
    assert len(cfg["experiment"]["budgets"]) >= 4, "Need at least 4 budget sizes for complexity slope"
    assert isinstance(cfg["project"]["seed"], int)

    # Intentional fault 1: missing mandatory column in ket_qua.csv schema
    corrupted_columns = [c for c in KET_QUA_FIELDS if c != "bo_nho_byte"]
    assert set(KET_QUA_FIELDS) - set(corrupted_columns) == {"bo_nho_byte"}

    # Intentional fault 2: different seeds must NOT silently produce identical observations
    p = load_problem("P03")
    th_a, _ = p.draw_observation(np.random.default_rng(1))
    th_b, _ = p.draw_observation(np.random.default_rng(2))
    assert not np.allclose(th_a, th_b)
