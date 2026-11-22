"""D-143 (3): the evaluation measures added before any v21 result."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conference_paper" / "scripts"))
import eval_extras as E      # noqa: E402


def test_pit_uniform_for_a_calibrated_count_forecast():
    rng = np.random.default_rng(0)
    lam = rng.uniform(0.5, 8.0, size=4000)
    y = rng.poisson(lam)
    draws = rng.poisson(lam[:, None], size=(4000, 2000))
    h = E.pit_histogram(E.pit_curve(draws, y))
    assert np.isclose(h.sum(), 1.0)
    assert np.abs(h - 0.1).max() < 0.012            # nonrandomized PIT is uniform even with the zero atom


def test_pit_detects_overconfidence():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 2, size=3000)
    draws = rng.normal(0, 1, size=(3000, 1000))      # too narrow: U-shaped PIT
    h = E.pit_histogram(E.pit_curve(draws, y))
    assert h[0] > 0.15 and h[-1] > 0.15 and h[4] < 0.07


def test_pit_point_mass_at_the_observation():
    curve = E.pit_curve(np.zeros((1, 10)), np.array([0.0]))      # all draws equal y: F(y−) = 0, F(y) = 1
    assert np.allclose(curve[0], E.PIT_GRID)


def test_interval_score_matches_definition():
    lo, hi, y = np.array([0.0, 0.0, 0.0]), np.array([10.0, 10.0, 10.0]), np.array([5.0, -2.0, 13.0])
    s = E.interval_score(lo, hi, y, 0.1)
    assert np.allclose(s, [10.0, 10.0 + 20 * 2, 10.0 + 20 * 3])


def test_reliability_and_brier():
    r = E.reliability(np.array([0.05, 0.05, 0.95, 0.95]), np.array([0, 0, 1, 1]))
    assert np.isclose(r["brier"], 0.0025)
    assert r["table"][0]["n"] == 2 and r["table"][9]["observed"] == 1.0


def test_robust_gain_reports_three_summaries():
    g = np.r_[np.full(95, 0.1), np.full(5, 20.0)]       # a few extreme units
    r = E.robust_gain(g, boot=200)
    assert r["median"]["estimate"] == 0.1
    assert r["trimmed10"]["estimate"] < r["mean"]["estimate"]


def test_k_curve_and_jensen_gap():
    rng = np.random.default_rng(2)
    base = rng.normal(-3, 0.5, size=500)
    a = base + rng.normal(0, 1.0, size=(5, 500))         # noisier members
    b = base + rng.normal(0, 0.3, size=(5, 500))
    curve = E.k_curve(a, b)
    assert [c["K"] for c in curve] == [1, 2, 3, 4, 5] and curve[-1]["subsets"] == 1
    assert curve[0]["jensen_with"] == 0.0 and curve[-1]["jensen_with"] > curve[-1]["jensen_without"] > 0
    assert curve[-1]["gain"] > curve[0]["gain"]           # mixing helps the noisier version more
    assert np.isclose(E.jensen_gap(a), float((E.mixture_logscore(a) - a.mean(0)).mean()))


def test_dispersion_ratio_near_one_when_calibrated():
    rng = np.random.default_rng(3)
    mu = rng.uniform(0, 10, size=3000)
    y = rng.normal(mu, 2.0)
    draws = rng.normal(mu[:, None], 2.0, size=(3000, 400))
    assert abs(E.dispersion_ratio(draws, y) - 1.0) < 0.08


def test_calibration_block_keys():
    rng = np.random.default_rng(4)
    lam = rng.uniform(0.5, 5, size=200)
    y = rng.poisson(lam); d = rng.poisson(lam[:, None], size=(200, 300))
    out = E.calibration_block(d, y, appeared=y > 0)
    for k in ("pit_hist", "dispersion", "cover50", "cover90", "width90", "interval_score90", "cover90_appeared", "n_appeared"):
        assert k in out
