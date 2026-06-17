"""Fitted-model results object: summary, forecasting, diagnostics."""
from __future__ import annotations

import numpy as np

from volkit.estimation import FitOutput


class GARCHResults:
    def __init__(self, fit: FitOutput, eps: np.ndarray):
        self._fit = fit
        self._eps = eps

    @property
    def params(self) -> dict[str, float]:
        return self._fit.params

    @property
    def conditional_volatility(self) -> np.ndarray:
        return np.sqrt(self._fit.sigma2)

    @property
    def std_resid(self) -> np.ndarray:
        return self._eps / self.conditional_volatility

    def aic(self) -> float:
        k = len(self._fit.params)
        return 2 * k - 2 * self._fit.loglik

    def bic(self) -> float:
        k = len(self._fit.params)
        return k * np.log(self._fit.n_obs) - 2 * self._fit.loglik

    def forecast(self, horizon: int = 1) -> np.ndarray:
        """h-step-ahead conditional variance forecast.

        TODO(impl): analytic recursion for GARCH/GJR (mean-reverts to the
        unconditional variance); simulation-based for EGARCH.
        """
        raise NotImplementedError

    def ljung_box_sq(self, lags: int = 10):
        """Ljung-Box on squared standardized residuals (should be insignificant
        if the model captured the ARCH structure). TODO(impl)."""
        raise NotImplementedError

    def summary(self) -> str:
        """Pretty table: params, SEs, t-stats, p-values, loglik, AIC/BIC,
        persistence, half-life. TODO(impl)."""
        raise NotImplementedError
