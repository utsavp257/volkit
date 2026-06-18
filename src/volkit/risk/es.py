"""Expected Shortfall (conditional). Closed forms for normal and standardized-t.

Expected Shortfall at level ``alpha`` is the mean loss conditional on the loss
exceeding VaR_alpha. With loss ``L = -(mu + sigma z)`` and ``z`` the standardized
innovation, ``ES_alpha = -(mu + sigma * E[z | z <= q_alpha])`` where ``q_alpha``
is the alpha-quantile of ``z``. Both functions return ES as a positive loss.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def es_normal(mu: float, sigma: float, alpha: float) -> float:
    """ES_alpha = -mu + sigma * phi(Phi^{-1}(alpha)) / alpha (positive loss)."""
    z = stats.norm.ppf(alpha)
    return -mu + sigma * stats.norm.pdf(z) / alpha


def es_student_t(mu: float, sigma: float, alpha: float, nu: float) -> float:
    """Expected Shortfall for a **standardized** (unit-variance) Student-t.

    For the textbook t with ``nu`` dof, the left-tail mean at its alpha-quantile
    ``t_q`` is ``-g_nu(t_q)/alpha * (nu + t_q^2)/(nu - 1)`` where ``g_nu`` is the
    t density. Rescaling by ``sqrt((nu-2)/nu)`` maps it to the unit-variance
    parameterization used for the innovations, giving

        E[z | z <= q_alpha] = -sqrt((nu-2)/nu) * g_nu(t_q)/alpha
                              * (nu + t_q^2)/(nu - 1)

    so ``ES = -(mu + sigma * E[z | z <= q_alpha])``. Converges to
    :func:`es_normal` as ``nu -> infinity``.
    """
    if nu <= 2.0:
        raise ValueError("standardized Student-t requires nu > 2")
    t_q = stats.t.ppf(alpha, nu)               # quantile of the textbook t
    pdf = stats.t.pdf(t_q, nu)
    scale = np.sqrt((nu - 2.0) / nu)           # textbook -> unit variance
    tail_mean_z = -scale * pdf / alpha * (nu + t_q ** 2) / (nu - 1.0)
    return float(-(mu + sigma * tail_mean_z))
