"""Rolling out-of-sample VaR/ES backtesting engine.

The production-flavored core of Phase 2. At each step we estimate the model on a
trailing (or expanding) window, produce the one-step-ahead VaR/ES for the next
day, record whether that day's realized return breaches it, and roll forward.

Re-estimation happens every ``refit_every`` days (full daily re-estimation is
expensive and rarely changes the forecast materially). The optimizer is
**warm-started** from the previous fit, which is where the performance work of
this loop shows up. Between refits the parameters are held fixed and only the
variance recursion is filtered forward to produce each day's forecast.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from volkit.estimation import backcast, inverse_transform
from volkit.forecast import one_step_variance
from volkit.risk.backtests import BacktestResult, run_backtest
from volkit.risk.es import es_normal, es_skewt, es_student_t
from volkit.risk.var import var_from_forecast


@dataclass
class BacktestReport:
    label: str
    alpha: float
    returns: np.ndarray          # out-of-sample realized returns
    var: np.ndarray              # one-step VaR forecasts (positive losses)
    es: np.ndarray               # one-step ES forecasts (positive losses)
    hits: np.ndarray             # 1 where the realized loss exceeded VaR
    index: np.ndarray | None     # dates for the out-of-sample window, if provided
    result: BacktestResult
    n_refits: int = 0            # re-estimations performed (0 for benchmark series)
    n_failed_refits: int = 0     # re-estimations that did not converge

    def to_text(self, title: str | None = None) -> str:
        r = self.result
        lines = []
        if title:
            lines.append(title)
            lines.append("=" * max(len(title), 56))
        rate = r.n_violations / r.n_obs if r.n_obs else float("nan")
        lines.append(f"out-of-sample obs : {r.n_obs}")
        lines.append(f"VaR level (alpha) : {self.alpha:.2%}")
        lines.append(f"violations        : {r.n_violations}  "
                     f"(expected {r.expected:.1f})")
        lines.append(f"violation rate    : {rate:.3%}  (nominal {self.alpha:.3%})")
        lines.append(f"Kupiec POF        : stat={r.kupiec_stat:7.3f}  "
                     f"p={r.kupiec_pvalue:.4f}  "
                     f"{'PASS' if r.kupiec_pvalue > 0.05 else 'FAIL'}")
        lines.append(f"Christoffersen CC : stat={r.christoffersen_stat:7.3f}  "
                     f"p={r.christoffersen_pvalue:.4f}  "
                     f"{'PASS' if r.christoffersen_pvalue > 0.05 else 'FAIL'}")
        if self.n_refits:
            lines.append(f"re-estimations    : {self.n_refits}  "
                         f"(non-converged: {self.n_failed_refits})")
        return "\n".join(lines)


def backtest_var_series(
    returns: np.ndarray,
    var: np.ndarray,
    alpha: float,
    start: int,
    label: str,
    index=None,
) -> BacktestReport:
    """Backtest a precomputed one-step VaR series over ``returns[start:]``.

    Lets the benchmark models (historical, EWMA) be scored on exactly the same
    out-of-sample window as the GARCH rolling backtest.
    """
    returns = np.asarray(returns, dtype=float)
    var = np.asarray(var, dtype=float)
    realized = returns[start:]
    var_oos = var[start:]
    hits = (realized < -var_oos).astype(int)
    result = run_backtest(hits, alpha)
    idx = None if index is None else np.asarray(index)[start:]
    return BacktestReport(
        label=label,
        alpha=alpha,
        returns=realized,
        var=var_oos,
        es=np.full_like(var_oos, np.nan),
        hits=hits,
        index=idx,
        result=result,
    )


def _one_step(spec, params: dict, train: np.ndarray) -> tuple[float, float]:
    """One-step-ahead (mu, sigma2) given fixed params and a training window.

    Filters the variance recursion over the window to obtain the last residual
    and variance, then applies the shared one-step forecast.
    """
    mu = params.get("mu", 0.0)
    eps = train - mu
    sigma2 = spec.recursion(params, eps, backcast(eps))
    s2n = one_step_variance(
        spec.family, spec.dist, params, float(eps[-1]), float(sigma2[-1])
    )
    return mu, s2n


def rolling_backtest(
    returns: np.ndarray,
    model,
    alpha: float = 0.05,
    window: int = 1000,
    refit_every: int = 10,
    expanding: bool = False,
    index=None,
    label: str | None = None,
) -> BacktestReport:
    """Run the rolling one-step VaR/ES backtest for a GARCH-family ``model``.

    Parameters
    ----------
    returns : np.ndarray
        Full return series (percent log returns).
    model : BaseGARCH
        Model spec to estimate at each refit.
    alpha : float
        VaR/ES tail level.
    window : int
        Trailing window length (initial estimation sample).
    refit_every : int
        Re-estimate every ``k`` days; hold parameters fixed in between.
    expanding : bool
        Use an expanding window (anchored at 0) instead of a rolling one.
    index : array-like, optional
        Dates aligned with ``returns``; the out-of-sample slice is attached to
        the report for plotting.
    label : str, optional
        Display label (defaults to the model class name).
    """
    returns = np.ascontiguousarray(returns, dtype=np.float64)
    n = returns.size
    if window >= n:
        raise ValueError(f"window ({window}) must be smaller than n ({n})")

    var_out = np.empty(n - window)
    es_out = np.empty(n - window)
    realized = returns[window:]

    params: dict | None = None
    theta_ws: np.ndarray | None = None
    n_refits = 0
    n_failed_refits = 0
    for j, i in enumerate(range(window, n)):
        start = 0 if expanding else i - window
        train = returns[start:i]
        if j % refit_every == 0:
            res = model.fit(train, x0=theta_ws, se=False, warn=False)
            n_refits += 1
            if not res.converged:
                n_failed_refits += 1
            params = res.params
            theta_ws = inverse_transform(params, model)

        mu, sigma2 = _one_step(model, params, train)
        sigma = np.sqrt(sigma2)
        nu = params.get("nu")
        lam = params.get("lambda")
        var_out[j] = var_from_forecast(mu, sigma, alpha, model.dist, nu, lam)
        if model.dist == "t":
            es_out[j] = es_student_t(mu, sigma, alpha, nu)
        elif model.dist == "skewt":
            es_out[j] = es_skewt(mu, sigma, alpha, nu, lam)
        else:
            es_out[j] = es_normal(mu, sigma, alpha)

    if n_failed_refits:
        warnings.warn(
            f"{n_failed_refits}/{n_refits} re-estimations did not converge during "
            f"the rolling backtest; their VaR forecasts may be unreliable.",
            stacklevel=2,
        )

    hits = (realized < -var_out).astype(int)
    result = run_backtest(hits, alpha)
    idx = None if index is None else np.asarray(index)[window:]
    return BacktestReport(
        label=label or type(model).__name__,
        alpha=alpha,
        returns=realized,
        var=var_out,
        es=es_out,
        hits=hits,
        index=idx,
        result=result,
        n_refits=n_refits,
        n_failed_refits=n_failed_refits,
    )
