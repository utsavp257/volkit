"""Baseline VaR models to beat: historical simulation and EWMA (RiskMetrics)."""
from __future__ import annotations

import numpy as np


def historical_var(returns: np.ndarray, alpha: float, window: int) -> np.ndarray:
    """Rolling empirical alpha-quantile over a trailing window. TODO(impl)."""
    raise NotImplementedError


def ewma_var(returns: np.ndarray, alpha: float, lam: float = 0.94) -> np.ndarray:
    """EWMA variance (sigma2_t = lam*sigma2_{t-1} + (1-lam)*r_{t-1}^2), then a
    Gaussian VaR off it. lam=0.94 is the RiskMetrics daily default. TODO(impl)."""
    raise NotImplementedError
