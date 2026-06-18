"""Fitted-model results object: summary, forecasting, diagnostics."""
from __future__ import annotations

import numpy as np
from scipy import stats

from volkit.estimation import FitOutput


class GARCHResults:
    """Wraps a :class:`~volkit.estimation.FitOutput` with reporting helpers.

    Parameters
    ----------
    fit : FitOutput
        Raw estimation output (params, log-likelihood, sigma2, SEs).
    eps : np.ndarray
        Mean-adjusted innovations ``y - mu``.
    spec : BaseGARCH
        The fitted model spec (used for family-aware forecasting/diagnostics).
    y : np.ndarray
        The original return series.
    """

    def __init__(self, fit: FitOutput, eps: np.ndarray, spec=None, y=None):
        self._fit = fit
        self._eps = np.asarray(eps, dtype=float)
        self._spec = spec
        self._y = None if y is None else np.asarray(y, dtype=float)

    # ------------------------------------------------------------------ #
    # Basic accessors                                                    #
    # ------------------------------------------------------------------ #
    @property
    def params(self) -> dict[str, float]:
        return self._fit.params

    @property
    def std_errors(self) -> dict[str, float]:
        return self._fit.std_errors

    @property
    def loglik(self) -> float:
        return self._fit.loglik

    @property
    def conditional_volatility(self) -> np.ndarray:
        return np.sqrt(self._fit.sigma2)

    @property
    def sigma2(self) -> np.ndarray:
        return self._fit.sigma2

    @property
    def std_resid(self) -> np.ndarray:
        return self._eps / self.conditional_volatility

    # ------------------------------------------------------------------ #
    # Information criteria & persistence                                 #
    # ------------------------------------------------------------------ #
    def aic(self) -> float:
        k = len(self._fit.params)
        return 2 * k - 2 * self._fit.loglik

    def bic(self) -> float:
        k = len(self._fit.params)
        return k * np.log(self._fit.n_obs) - 2 * self._fit.loglik

    def persistence(self) -> float:
        """Variance persistence: how slowly a shock decays.

        GARCH: ``alpha + beta``. GJR: ``alpha + beta + gamma/2`` (symmetric
        innovations). EGARCH: ``beta`` (the AR coefficient on log-variance).
        """
        p = self._fit.params
        fam = getattr(self._spec, "family", "garch")
        if fam == "garch":
            return p["alpha"] + p["beta"]
        if fam == "gjr":
            return p["alpha"] + p["beta"] + p["gamma"] / 2.0
        return p["beta"]  # egarch

    def half_life(self) -> float:
        """Half-life of a variance shock, in periods: ``ln(0.5)/ln(persistence)``."""
        pers = self.persistence()
        if not (0.0 < pers < 1.0):
            return float("inf")
        return float(np.log(0.5) / np.log(pers))

    # ------------------------------------------------------------------ #
    # Forecasting                                                        #
    # ------------------------------------------------------------------ #
    def forecast(self, horizon: int = 1) -> np.ndarray:
        """``horizon``-step-ahead conditional variance forecast.

        Closed-form mean-reverting recursion for GARCH/GJR; Monte-Carlo
        simulation for EGARCH (no closed form for the variance level).

        Returns
        -------
        np.ndarray
            Length-``horizon`` array of forecast variances for ``t+1 .. t+h``.
        """
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        fam = getattr(self._spec, "family", "garch")
        p = self._fit.params
        sigma2 = self._fit.sigma2
        eps = self._eps

        if fam in ("garch", "gjr"):
            return self._forecast_analytic(fam, p, sigma2, eps, horizon)
        return self._forecast_egarch_sim(p, sigma2, eps, horizon)

    @staticmethod
    def _forecast_analytic(fam, p, sigma2, eps, horizon):
        out = np.empty(horizon)
        last_eps2 = eps[-1] ** 2
        last_s2 = sigma2[-1]
        if fam == "garch":
            decay = p["alpha"] + p["beta"]
            shock = p["alpha"] * last_eps2 + p["beta"] * last_s2
        else:  # gjr: leverage active on the last (observed) shock
            lev = p["gamma"] if eps[-1] < 0.0 else 0.0
            decay = p["alpha"] + p["beta"] + p["gamma"] / 2.0
            shock = (p["alpha"] + lev) * last_eps2 + p["beta"] * last_s2
        out[0] = p["omega"] + shock
        for h in range(1, horizon):
            out[h] = p["omega"] + decay * out[h - 1]
        return out

    def _forecast_egarch_sim(self, p, sigma2, eps, horizon, n_paths=20000):
        from volkit.distributions import e_abs_standardized_t

        rng = np.random.default_rng(12345)
        if self._spec is not None and self._spec.dist == "t":
            nu = p["nu"]
            e_abs = e_abs_standardized_t(nu)
            z = rng.standard_t(nu, size=(n_paths, horizon)) * np.sqrt((nu - 2.0) / nu)
        else:
            e_abs = np.sqrt(2.0 / np.pi)
            z = rng.standard_normal(size=(n_paths, horizon))

        log_s2 = np.full(n_paths, np.log(sigma2[-1]))
        z_prev = np.full(n_paths, eps[-1] / np.sqrt(sigma2[-1]))
        out = np.empty(horizon)
        for h in range(horizon):
            log_s2 = (
                p["omega"]
                + p["alpha"] * (np.abs(z_prev) - e_abs)
                + p["gamma"] * z_prev
                + p["beta"] * log_s2
            )
            out[h] = float(np.mean(np.exp(log_s2)))
            z_prev = z[:, h]
        return out

    # ------------------------------------------------------------------ #
    # Diagnostics                                                        #
    # ------------------------------------------------------------------ #
    def ljung_box(self, lags: int = 10):
        """Ljung-Box Q-test on the standardized residuals (level)."""
        return _ljung_box(self.std_resid, lags)

    def ljung_box_sq(self, lags: int = 10):
        """Ljung-Box on **squared** standardized residuals.

        A well-specified model leaves no autocorrelation in z^2, so a large
        p-value here indicates the ARCH structure was captured.

        Returns
        -------
        (stat, pvalue) : tuple[float, float]
        """
        return _ljung_box(self.std_resid ** 2, lags)

    # ------------------------------------------------------------------ #
    # Summary                                                            #
    # ------------------------------------------------------------------ #
    def summary(self) -> str:
        p = self._fit.params
        se = self._fit.std_errors
        lines = []
        name = type(self._spec).__name__ if self._spec is not None else "GARCH"
        dist = getattr(self._spec, "dist", "normal")
        lines.append(f"{name}  dist={dist}  n={self._fit.n_obs}")
        lines.append("=" * 64)
        lines.append(f"{'param':>8} {'estimate':>12} {'std.err':>12} "
                     f"{'t-stat':>10} {'p-value':>10}")
        lines.append("-" * 64)
        for k in p:
            est = p[k]
            s = se.get(k, float("nan"))
            t = est / s if s and np.isfinite(s) and s > 0 else float("nan")
            pval = 2.0 * stats.norm.sf(abs(t)) if np.isfinite(t) else float("nan")
            lines.append(f"{k:>8} {est:12.6f} {s:12.6f} {t:10.3f} {pval:10.4f}")
        lines.append("-" * 64)
        lines.append(f"log-likelihood: {self._fit.loglik:.4f}")
        lines.append(f"AIC: {self.aic():.4f}    BIC: {self.bic():.4f}")
        lq_stat, lq_p = self.ljung_box_sq(10)
        lines.append(
            f"persistence: {self.persistence():.4f}    "
            f"half-life: {self.half_life():.2f} periods"
        )
        lines.append(f"Ljung-Box(10) on z^2: stat={lq_stat:.3f}, p={lq_p:.4f}")
        lines.append(f"converged: {self._fit.converged}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return self.summary()


def _ljung_box(x: np.ndarray, lags: int) -> tuple[float, float]:
    """Ljung-Box Q statistic and chi^2(lags) p-value for series ``x``."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.size
    denom = np.sum(x ** 2)
    q = 0.0
    for k in range(1, lags + 1):
        rk = np.sum(x[k:] * x[:-k]) / denom
        q += rk ** 2 / (n - k)
    stat = n * (n + 2) * q
    pval = float(stats.chi2.sf(stat, lags))
    return float(stat), pval
