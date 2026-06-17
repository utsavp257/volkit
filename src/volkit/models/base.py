"""Abstract base for GARCH-family models.

A model is mostly a *spec*: which recursion, which parameter names, which
transform, which distribution. The estimation machinery is shared.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from volkit.estimation import fit_mle
from volkit.results import GARCHResults


class BaseGARCH(ABC):
    def __init__(self, dist: str = "normal"):
        self.dist = dist  # "normal" | "t"

    @property
    @abstractmethod
    def param_names(self) -> list[str]:
        ...

    @abstractmethod
    def recursion(self, params: dict[str, float], eps: np.ndarray, backcast: float) -> np.ndarray:
        """Return the conditional variance path."""

    def fit(self, returns: np.ndarray) -> GARCHResults:
        """De-mean returns into eps, run MLE, wrap in GARCHResults.

        TODO(impl): handle the constant mean mu as a free parameter (or subtract
        the sample mean for a simpler v0). backcast = sample variance of eps.
        """
        eps = np.asarray(returns, dtype=float)
        fit = fit_mle(eps, spec=self)
        return GARCHResults(fit, eps)
