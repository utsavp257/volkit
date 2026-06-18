"""Abstract base for GARCH-family models.

A model is mostly a *spec*: which recursion, which parameter names, which
transform family, which innovation distribution. The estimation machinery in
``volkit.estimation`` is shared across every model and reads these attributes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from volkit.estimation import fit_mle
from volkit.results import GARCHResults


class BaseGARCH(ABC):
    #: transform family used by the optimizer: "garch" | "gjr" | "egarch"
    family: str

    def __init__(self, dist: str = "normal", mean: str = "constant"):
        if dist not in ("normal", "t", "skewt"):
            raise ValueError(f"dist must be 'normal', 't', or 'skewt', got {dist!r}")
        if mean not in ("constant", "zero"):
            raise ValueError(f"mean must be 'constant' or 'zero', got {mean!r}")
        self.dist = dist  # "normal" | "t" | "skewt"
        self.mean = mean  # "constant" (estimate mu) | "zero"

    def _tail_param_names(self) -> list[str]:
        if self.dist == "t":
            return ["nu"]
        if self.dist == "skewt":
            return ["nu", "lambda"]
        return []

    @property
    @abstractmethod
    def param_names(self) -> list[str]:
        """Variance-equation parameter names (plus ``nu`` when ``dist='t'``)."""
        ...

    @abstractmethod
    def recursion(
        self, params: dict[str, float], eps: np.ndarray, backcast: float
    ) -> np.ndarray:
        """Return the conditional variance path ``sigma2`` for innovations ``eps``."""

    def fit(
        self, returns: np.ndarray, x0: np.ndarray | None = None, se: bool = True,
        warn: bool = True, cov_type: str = "robust",
    ) -> GARCHResults:
        """Estimate the model by maximum likelihood and wrap the fit.

        The constant mean ``mu`` (when ``mean='constant'``) is estimated jointly
        with the variance parameters; ``eps = returns - mu``. The variance
        recursion is seeded with an EWMA backcast of ``eps**2``.

        ``se=False`` skips the standard-error computation (used by the rolling
        backtest, where only point estimates drive the next VaR forecast).
        ``warn=False`` suppresses the non-convergence warning. ``cov_type``
        selects "robust" (Bollerslev-Wooldridge sandwich, default) or "hessian"
        standard errors.
        """
        y = np.ascontiguousarray(returns, dtype=np.float64)
        fit = fit_mle(y, spec=self, x0=x0, se=se, warn=warn, cov_type=cov_type)
        mu = fit.params.get("mu", 0.0)
        eps = y - mu
        return GARCHResults(fit, eps=eps, spec=self, y=y)
