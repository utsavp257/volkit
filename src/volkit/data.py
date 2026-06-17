"""Data loading and return construction.

Keep all network/IO here so the estimation code stays pure and testable.

Conventions shipped by this module
----------------------------------
* Prices are **adjusted close** (splits/dividends handled by the data source),
  so returns reflect a total-return series.
* Returns are **log returns** ``r_t = ln(P_t / P_{t-1})`` scaled to **percent**
  (``x100``) by default. Percent scaling keeps the optimizer well conditioned;
  it inflates the level of ``omega`` by ``100**2`` relative to fractional
  returns, which is why the scaling is stated explicitly here.
* De-meaning is **off** by default: the GARCH models estimate the mean
  separately (a constant-mean term), so we hand them raw returns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path("data_cache")


def _cache_path(ticker: str, start: str | None, end: str | None) -> Path:
    safe = ticker.replace("^", "_").replace("/", "_")
    return CACHE_DIR / f"{safe}__{start}__{end}.csv"


def load_prices(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
) -> pd.Series:
    """Fetch adjusted-close prices as a date-indexed ``pd.Series``.

    Tries ``yfinance`` first, falls back to Stooq via ``pandas-datareader``.
    Results are cached under ``data_cache/`` so repeated development runs do not
    refetch.

    Parameters
    ----------
    ticker : str
        Symbol, e.g. ``"^GSPC"`` (S&P 500 index) or ``"SPY"``.
    start, end : str or None
        ISO date bounds (``"2004-01-01"``). ``None`` means unbounded.
    use_cache : bool
        Read/write the on-disk cache.

    Returns
    -------
    pd.Series
        Adjusted close indexed by ``DatetimeIndex``, name ``ticker``.
    """
    cache = _cache_path(ticker, start, end)
    if use_cache and cache.exists():
        s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        s.name = ticker
        return s

    prices = _fetch_prices(ticker, start, end)
    prices = prices.dropna()
    if prices.empty:
        raise ValueError(f"No price data returned for {ticker!r} ({start}..{end}).")

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_frame(name=ticker).to_csv(cache)
    return prices


def _fetch_prices(ticker: str, start: str | None, end: str | None) -> pd.Series:
    """Try yfinance, then Stooq. Raises if both are unavailable."""
    errors: list[str] = []
    try:
        import yfinance as yf

        df = yf.download(
            ticker,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df is not None and not df.empty:
            close = df["Close"]
            if isinstance(close, pd.DataFrame):  # multi-ticker shape
                close = close.iloc[:, 0]
            s = close.astype(float)
            s.name = ticker
            return s
        errors.append("yfinance returned no rows")
    except Exception as exc:  # pragma: no cover - network dependent
        errors.append(f"yfinance: {exc}")

    try:  # pragma: no cover - network dependent
        from pandas_datareader import data as pdr

        df = pdr.DataReader(ticker, "stooq", start=start, end=end)
        if df is not None and not df.empty:
            s = df["Close"].astype(float).sort_index()
            s.name = ticker
            return s
        errors.append("stooq returned no rows")
    except Exception as exc:  # pragma: no cover - network dependent
        errors.append(f"stooq: {exc}")

    raise RuntimeError(
        f"Could not fetch prices for {ticker!r}. Tried: " + "; ".join(errors)
    )


def to_log_returns(
    prices: pd.Series, scale: float = 100.0, demean: bool = False
) -> np.ndarray:
    """Convert a price series to (optionally de-meaned) percent log returns.

    Parameters
    ----------
    prices : pd.Series
        Adjusted close indexed by date.
    scale : float
        Multiplier applied to log returns. ``100.0`` yields percent returns.
    demean : bool
        Subtract the sample mean. Off by default (models estimate the mean).

    Returns
    -------
    np.ndarray
        Contiguous ``float64`` array of returns with NaNs dropped.
    """
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index()
    p = prices.astype(float)
    r = np.log(p / p.shift(1)).dropna().to_numpy() * scale
    if demean:
        r = r - r.mean()
    return np.ascontiguousarray(r, dtype=np.float64)


def load_returns(ticker: str, **kwargs) -> np.ndarray:
    """Convenience wrapper: :func:`load_prices` then :func:`to_log_returns`.

    Keyword arguments are split between the two: ``start``, ``end``,
    ``use_cache`` go to :func:`load_prices`; ``scale``, ``demean`` go to
    :func:`to_log_returns`.
    """
    price_keys = {"start", "end", "use_cache"}
    price_kwargs = {k: v for k, v in kwargs.items() if k in price_keys}
    ret_kwargs = {k: v for k, v in kwargs.items() if k not in price_keys}
    prices = load_prices(ticker, **price_kwargs)
    return to_log_returns(prices, **ret_kwargs)
