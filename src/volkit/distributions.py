"""Innovation distributions: per-observation log-likelihood and quantiles.

Each distribution provides:
  - loglik(eps, sigma2, ...)  -> total log-likelihood (float)
  - quantile(alpha, ...)      -> alpha-quantile of the STANDARDIZED dist
The quantile feeds the VaR computation in Phase 2.

All Student-t machinery uses the **standardized** t: the unit-variance
reparameterization with nu > 2 degrees of freedom, so that the conditional
variance is carried entirely by sigma2 (not by the distribution's own scale).
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats


def normal_loglik(eps: np.ndarray, sigma2: np.ndarray) -> float:
    """ell = -0.5 * sum[ ln(2pi) + ln sigma2 + eps^2/sigma2 ]."""
    return -0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + eps ** 2 / sigma2)


def student_t_loglik(eps: np.ndarray, sigma2: np.ndarray, nu: float) -> float:
    """Standardized Student-t (nu > 2), scaled so Var(z) = 1.

    ell = sum[ lnGamma((nu+1)/2) - lnGamma(nu/2) - 0.5 ln(pi (nu-2))
               - 0.5 ln sigma2 - (nu+1)/2 * ln(1 + eps^2/(sigma2 (nu-2))) ]
    """
    if nu <= 2.0:
        return -np.inf
    const = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * np.log(np.pi * (nu - 2.0))
    )
    z2 = eps ** 2 / sigma2
    ll = (
        const
        - 0.5 * np.log(sigma2)
        - (nu + 1.0) / 2.0 * np.log1p(z2 / (nu - 2.0))
    )
    return float(np.sum(ll))


def normal_quantile(alpha: float) -> float:
    """alpha-quantile of N(0,1)."""
    return float(stats.norm.ppf(alpha))


def student_t_quantile(alpha: float, nu: float) -> float:
    """alpha-quantile of the standardized (unit-variance) Student-t.

    scipy's ``t.ppf`` returns the quantile of the textbook t (variance
    ``nu/(nu-2)``); rescaling by ``sqrt((nu-2)/nu)`` maps it to the
    unit-variance parameterization used throughout the library.
    """
    if nu <= 2.0:
        raise ValueError("standardized Student-t requires nu > 2")
    return float(stats.t.ppf(alpha, nu) * np.sqrt((nu - 2.0) / nu))


def e_abs_standardized_t(nu: float) -> float:
    """E|z| for a standardized (unit-variance) Student-t with nu > 2 dof.

    Used by EGARCH, whose recursion subtracts E|z| from |z|. Derived from
    E|T_nu| for the textbook t and the unit-variance rescaling; it converges to
    the Gaussian value sqrt(2/pi) as nu -> infinity.

        E|z| = 2 sqrt(nu-2) * Gamma((nu+1)/2) / ( sqrt(pi) (nu-1) Gamma(nu/2) )
    """
    if nu <= 2.0:
        raise ValueError("standardized Student-t requires nu > 2")
    log_ratio = special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0)
    return float(
        2.0 * np.sqrt(nu - 2.0) * np.exp(log_ratio) / (np.sqrt(np.pi) * (nu - 1.0))
    )
