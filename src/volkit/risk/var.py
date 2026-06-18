"""One-step-ahead Value-at-Risk from a fitted conditional model.

VaR_alpha(t) = -(mu + sigma_t * q_alpha), reported as a positive loss, where
q_alpha is the alpha-quantile of the STANDARDIZED innovation distribution
(a negative number for the small alphas used in risk management).
"""
from __future__ import annotations

from volkit.distributions import normal_quantile, skewt_quantile, student_t_quantile


def var_from_forecast(mu: float, sigma: float, alpha: float,
                      dist: str = "normal", nu: float | None = None,
                      lam: float | None = None) -> float:
    """One-step Value-at-Risk at level ``alpha`` (e.g. 0.01, 0.05).

    Parameters
    ----------
    mu : float
        Conditional mean for the horizon.
    sigma : float
        Conditional standard deviation (``sqrt`` of the variance forecast).
    alpha : float
        Tail probability (0.05 = 95% VaR).
    dist : {"normal", "t", "skewt"}
        Innovation distribution.
    nu : float, optional
        Degrees of freedom (required when ``dist`` is ``"t"`` or ``"skewt"``).
    lam : float, optional
        Skewness parameter (required when ``dist="skewt"``).

    Returns
    -------
    float
        VaR as a positive loss: ``-(mu + sigma * q_alpha)``.
    """
    if dist == "normal":
        q = normal_quantile(alpha)
    elif dist == "t":
        if nu is None:
            raise ValueError("nu is required for dist='t'")
        q = student_t_quantile(alpha, nu)
    elif dist == "skewt":
        if nu is None or lam is None:
            raise ValueError("nu and lam are required for dist='skewt'")
        q = skewt_quantile(alpha, nu, lam)
    else:
        raise ValueError(f"unknown dist {dist!r}")
    return -(mu + sigma * q)
