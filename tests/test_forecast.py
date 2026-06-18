"""Conditional-variance forecasting: shared helpers in volkit.forecast."""
import numpy as np
import pytest

from volkit.forecast import one_step_variance, variance_forecast


def test_one_step_garch_matches_formula():
    p = {"omega": 0.02, "alpha": 0.05, "beta": 0.92}
    s2 = one_step_variance("garch", "normal", p, last_eps=-1.5, last_sigma2=1.3)
    assert s2 == pytest.approx(0.02 + 0.05 * 1.5 ** 2 + 0.92 * 1.3)


def test_one_step_gjr_leverage_on_negative_shock():
    p = {"omega": 0.02, "alpha": 0.03, "gamma": 0.06, "beta": 0.90}
    neg = one_step_variance("gjr", "normal", p, last_eps=-1.0, last_sigma2=1.0)
    pos = one_step_variance("gjr", "normal", p, last_eps=+1.0, last_sigma2=1.0)
    # a negative shock of equal magnitude must raise variance more
    assert neg > pos
    assert pos == pytest.approx(0.02 + 0.03 + 0.90)
    assert neg == pytest.approx(0.02 + (0.03 + 0.06) + 0.90)


def test_garch_forecast_mean_reverts():
    p = {"omega": 0.02, "alpha": 0.05, "beta": 0.92}
    fc = variance_forecast("garch", "normal", p, last_eps=3.0, last_sigma2=2.0,
                           horizon=500)
    uncond = p["omega"] / (1 - p["alpha"] - p["beta"])
    assert fc.shape == (500,)
    assert fc[-1] == pytest.approx(uncond, rel=1e-3)


def test_egarch_skewt_forecast_runs_and_is_positive():
    # regression: skewt must not silently fall back to the normal branch
    p = {"omega": -0.05, "alpha": 0.12, "gamma": -0.08, "beta": 0.97,
         "nu": 6.0, "lambda": -0.15}
    fc = variance_forecast("egarch", "skewt", p, last_eps=-2.0, last_sigma2=1.5,
                           horizon=10, n_paths=5000)
    assert fc.shape == (10,)
    assert np.all(fc > 0)


def test_forecast_rejects_bad_horizon():
    p = {"omega": 0.02, "alpha": 0.05, "beta": 0.92}
    with pytest.raises(ValueError):
        variance_forecast("garch", "normal", p, 1.0, 1.0, horizon=0)
