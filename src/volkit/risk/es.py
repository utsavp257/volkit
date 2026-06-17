"""Expected Shortfall (conditional). Closed forms for normal and standardized-t."""
from __future__ import annotations

import numpy as np
from scipy import stats


def es_normal(mu: float, sigma: float, alpha: float) -> float:
    """ES_alpha = -mu + sigma * phi(Phi^{-1}(alpha)) / alpha (positive loss)."""
    z = stats.norm.ppf(alpha)
    return -mu + sigma * stats.norm.pdf(z) / alpha


def es_student_t(mu: float, sigma: float, alpha: float, nu: float) -> float:
    """ES for the standardized Student-t. TODO(impl): use the closed form in
    terms of the t density at its alpha-quantile, with the unit-variance scaling.
    """
    raise NotImplementedError
