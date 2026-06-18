"""Conditional-variance forecasting, shared by the results object and the
rolling backtest engine.

The math lives here as pure functions of ``(family, dist, params, last_eps,
last_sigma2, horizon)`` so there is a single implementation:

* ``one_step_variance`` — the next-step variance (the workhorse of the rolling
  one-step VaR loop, and the first step of any multi-step path).
* ``variance_forecast`` — the full ``t+1 .. t+h`` term structure: a closed-form
  mean-reverting recursion for GARCH/GJR, and a Monte-Carlo simulation for
  EGARCH (whose variance *level* has no closed form because it is the
  exponential of an ARMA-like log-variance process).
"""
from __future__ import annotations

import numpy as np

from volkit.distributions import (
    e_abs_skewt,
    e_abs_standardized_t,
    skewt_rvs,
)


def _e_abs(dist: str, params: dict) -> float:
    """E|z| under the innovation distribution (EGARCH needs it)."""
    if dist == "t":
        return e_abs_standardized_t(params["nu"])
    if dist == "skewt":
        return e_abs_skewt(params["nu"], params["lambda"])
    return np.sqrt(2.0 / np.pi)


def _persistence(family: str, params: dict) -> float:
    if family == "garch":
        return params["alpha"] + params["beta"]
    if family == "gjr":
        return params["alpha"] + params["beta"] + params["gamma"] / 2.0
    return params["beta"]  # egarch


def one_step_variance(
    family: str, dist: str, params: dict, last_eps: float, last_sigma2: float
) -> float:
    """One-step-ahead conditional variance given the last residual and variance."""
    if family == "garch":
        return (params["omega"] + params["alpha"] * last_eps ** 2
                + params["beta"] * last_sigma2)
    if family == "gjr":
        lev = params["gamma"] if last_eps < 0.0 else 0.0
        return (params["omega"] + (params["alpha"] + lev) * last_eps ** 2
                + params["beta"] * last_sigma2)
    # egarch
    z = last_eps / np.sqrt(last_sigma2)
    e_abs = _e_abs(dist, params)
    ln = (params["omega"] + params["alpha"] * (abs(z) - e_abs)
          + params["gamma"] * z + params["beta"] * np.log(last_sigma2))
    return float(np.exp(ln))


def variance_forecast(
    family: str,
    dist: str,
    params: dict,
    last_eps: float,
    last_sigma2: float,
    horizon: int,
    n_paths: int = 20000,
    seed: int = 12345,
) -> np.ndarray:
    """Length-``horizon`` conditional variance forecast for ``t+1 .. t+h``."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if family in ("garch", "gjr"):
        return _analytic_forecast(family, params, last_eps, last_sigma2, horizon)
    return _egarch_sim_forecast(
        dist, params, last_eps, last_sigma2, horizon, n_paths, seed
    )


def _analytic_forecast(family, params, last_eps, last_sigma2, horizon):
    """Mean-reverting closed form: sigma2_{t+h} -> omega/(1 - persistence)."""
    out = np.empty(horizon)
    out[0] = one_step_variance(family, "normal", params, last_eps, last_sigma2)
    decay = _persistence(family, params)
    for h in range(1, horizon):
        out[h] = params["omega"] + decay * out[h - 1]
    return out


def _egarch_sim_forecast(dist, params, last_eps, last_sigma2, horizon, n_paths, seed):
    rng = np.random.default_rng(seed)
    e_abs = _e_abs(dist, params)
    if dist == "t":
        nu = params["nu"]
        z = rng.standard_t(nu, size=(n_paths, horizon)) * np.sqrt((nu - 2.0) / nu)
    elif dist == "skewt":
        z = skewt_rvs((n_paths, horizon), params["nu"], params["lambda"], rng)
    else:
        z = rng.standard_normal(size=(n_paths, horizon))

    log_s2 = np.full(n_paths, np.log(last_sigma2))
    z_prev = np.full(n_paths, last_eps / np.sqrt(last_sigma2))
    out = np.empty(horizon)
    for h in range(horizon):
        log_s2 = (params["omega"] + params["alpha"] * (np.abs(z_prev) - e_abs)
                  + params["gamma"] * z_prev + params["beta"] * log_s2)
        out[h] = float(np.mean(np.exp(log_s2)))
        z_prev = z[:, h]
    return out
