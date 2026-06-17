"""One-step-ahead Value-at-Risk from a fitted conditional model.

VaR_alpha(t) = -(mu + sigma_t * q_alpha), reported as a positive loss, where
q_alpha is the alpha-quantile of the STANDARDIZED innovation distribution.
"""
from __future__ import annotations

import numpy as np


def var_from_forecast(mu: float, sigma: float, alpha: float,
                      dist: str = "normal", nu: float | None = None) -> float:
    """Compute one-step VaR at level alpha (e.g. 0.01, 0.05).

    TODO(impl): pull q_alpha from volkit.distributions (normal_quantile /
    student_t_quantile). Return positive loss = -(mu + sigma * q_alpha).
    """
    raise NotImplementedError
