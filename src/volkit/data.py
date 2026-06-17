"""Data loading and return construction.

Keep all network/IO here so the estimation code stays pure and testable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_prices(ticker: str, start: str | None = None, end: str | None = None) -> pd.Series:
    """Fetch adjusted close prices.

    TODO(impl): use yfinance (or pandas-datareader/Stooq as fallback). Return a
    pd.Series of adjusted close indexed by date. Cache to data_cache/ to avoid
    refetching during development.
    """
    raise NotImplementedError


def to_log_returns(prices: pd.Series, scale: float = 100.0, demean: bool = False) -> np.ndarray:
    """Log returns r_t = ln(P_t / P_{t-1}), optionally scaled and de-meaned.

    Scaling by 100 (percent returns) keeps the optimizer well-conditioned; note
    this changes the magnitude of omega. Document the convention you ship.

    TODO(impl): drop NaNs, validate monotonic index, return a contiguous
    float64 ndarray.
    """
    raise NotImplementedError


def load_returns(ticker: str, **kwargs) -> np.ndarray:
    """Convenience: load_prices then to_log_returns."""
    raise NotImplementedError
