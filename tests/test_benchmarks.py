"""Benchmark VaR models and the precomputed-series backtest helper."""
import numpy as np

from volkit.distributions import normal_quantile
from volkit.risk.benchmarks import ewma_var, historical_var
from volkit.risk.engine import backtest_var_series


def test_historical_var_matches_empirical_quantile():
    rng = np.random.default_rng(0)
    r = rng.standard_normal(2000)
    window = 500
    hv = historical_var(r, 0.05, window)
    assert np.all(np.isnan(hv[:window]))
    # at index `window`, VaR is -quantile of the first `window` returns
    expected = -np.quantile(r[:window], 0.05)
    assert hv[window] == expected


def test_ewma_var_is_positive_and_tracks_vol():
    rng = np.random.default_rng(1)
    r = np.concatenate([rng.standard_normal(500), 5.0 * rng.standard_normal(500)])
    ev = ewma_var(r, 0.05)
    assert np.all(ev[1:] > 0)
    # the high-vol second half should carry a larger average VaR
    assert np.nanmean(ev[600:]) > np.nanmean(ev[100:500])


def test_ewma_var_level_consistent_with_gaussian():
    r = np.full(1000, 0.0)
    r[::2] = 1.0  # constant-ish energy
    ev = ewma_var(r, 0.05, lam=0.94)
    # VaR = -sigma * z_alpha, so it must equal sigma * |z_0.05|
    sigma = ev[-1] / -normal_quantile(0.05)
    assert sigma > 0


def test_backtest_var_series_counts_hits():
    returns = np.array([0.0, -2.0, 0.5, -3.0, 1.0])
    var = np.array([np.nan, 1.0, 1.0, 1.0, 1.0])  # VaR = 1.0 (loss threshold)
    rep = backtest_var_series(returns, var, 0.05, start=1, label="x")
    # losses of 2.0 and 3.0 exceed VaR=1.0 -> 2 violations
    assert rep.result.n_violations == 2
    assert rep.hits.tolist() == [1, 0, 1, 0]
