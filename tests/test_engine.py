"""Rolling out-of-sample backtest engine — the centerpiece of the risk module."""
import numpy as np
import pytest

from volkit import GARCH
from volkit.risk.engine import rolling_backtest
from volkit.risk.var import var_from_forecast


def _sim_garch(n, seed, omega=0.03, alpha=0.08, beta=0.90):
    rng = np.random.default_rng(seed)
    eps = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        s2 = omega + alpha * (eps[t - 1] ** 2 if t else 0.0) + beta * s2
        eps[t] = np.sqrt(s2) * rng.standard_normal()
    return eps


def test_shapes_alignment_and_hit_definition():
    r = _sim_garch(1500, 0)
    window = 500
    rep = rolling_backtest(r, GARCH(1, 1, dist="t", mean="zero"),
                           alpha=0.05, window=window, refit_every=25)
    n_oos = 1500 - window
    assert rep.result.n_obs == n_oos
    assert rep.var.shape == (n_oos,)
    assert rep.returns.shape == (n_oos,)
    assert rep.hits.shape == (n_oos,)
    assert np.all(np.isfinite(rep.var)) and np.all(rep.var > 0)
    assert set(np.unique(rep.hits)).issubset({0, 1})
    # the realized out-of-sample returns must be returns[window:]
    assert np.array_equal(rep.returns, r[window:])
    # a hit is exactly a loss exceeding VaR
    assert np.array_equal(rep.hits, (rep.returns < -rep.var).astype(int))
    assert rep.result.n_violations == int(rep.hits.sum())
    # refit accounting is surfaced
    assert rep.n_refits > 0
    assert 0 <= rep.n_failed_refits <= rep.n_refits


def test_first_oos_var_matches_manual_fit():
    r = _sim_garch(1500, 1)
    window = 500
    rep = rolling_backtest(r, GARCH(1, 1, dist="t", mean="zero"),
                           alpha=0.05, window=window, refit_every=10)
    # the engine refits at the first step on r[:window]; reproduce it by hand
    res = GARCH(1, 1, dist="t", mean="zero").fit(r[:window], se=False)
    sigma = np.sqrt(res.forecast(1)[0])
    expected = var_from_forecast(0.0, sigma, 0.05, "t", res.params["nu"])
    assert rep.var[0] == pytest.approx(expected, rel=1e-6)


def test_well_calibrated_dgp_is_not_rejected():
    # VaR on the true DGP should not be (strongly) rejected by Kupiec
    r = _sim_garch(3000, 7)
    rep = rolling_backtest(r, GARCH(1, 1, dist="normal", mean="zero"),
                           alpha=0.05, window=1000, refit_every=10)
    assert rep.result.kupiec_pvalue > 0.01


def test_expanding_window_runs_and_aligns():
    r = _sim_garch(1200, 3)
    window = 400
    rep = rolling_backtest(r, GARCH(1, 1, mean="zero"), alpha=0.05,
                           window=window, refit_every=50, expanding=True)
    assert rep.result.n_obs == 1200 - window
    assert np.all(rep.var > 0)


def test_window_must_be_smaller_than_sample():
    r = _sim_garch(300, 0)
    with pytest.raises(ValueError):
        rolling_backtest(r, GARCH(1, 1), alpha=0.05, window=300)
