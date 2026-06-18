"""Baseline VaR models to beat: historical simulation and EWMA (RiskMetrics).

Both return a one-step VaR series aligned with ``returns``: entry ``t`` is the
VaR forecast for day ``t`` using only information up to ``t-1`` (so it is
directly comparable to the GARCH rolling backtest). Warm-up entries that cannot
be computed are ``nan``. VaR is a positive loss.
"""
from __future__ import annotations

import numpy as np

from volkit.distributions import normal_quantile


def historical_var(returns: np.ndarray, alpha: float, window: int) -> np.ndarray:
    """Historical-simulation VaR: rolling empirical alpha-quantile of losses.

    ``VaR_t = -quantile(returns[t-window : t], alpha)``.
    """
    returns = np.asarray(returns, dtype=float)
    n = returns.size
    out = np.full(n, np.nan)
    for t in range(window, n):
        out[t] = -np.quantile(returns[t - window:t], alpha)
    return out


def ewma_var(returns: np.ndarray, alpha: float, lam: float = 0.94,
             window: int | None = None) -> np.ndarray:
    """EWMA (RiskMetrics) Gaussian VaR.

    ``sigma2_t = lam * sigma2_{t-1} + (1 - lam) * returns_{t-1}^2``; VaR is then
    Gaussian off ``sigma_t``. ``lam=0.94`` is the RiskMetrics daily default.
    The recursion is seeded with the sample variance of the first ``window``
    (or all, if ``window`` is None) observations.
    """
    returns = np.asarray(returns, dtype=float)
    n = returns.size
    seed = returns[:window] if window else returns
    sigma2 = float(np.var(seed))
    z = normal_quantile(alpha)
    out = np.full(n, np.nan)
    for t in range(1, n):
        sigma2 = lam * sigma2 + (1.0 - lam) * returns[t - 1] ** 2
        out[t] = -np.sqrt(sigma2) * z  # mu = 0
    return out
