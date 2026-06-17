"""Innovation distributions: per-observation log-likelihood and quantiles.

Each distribution provides:
  - loglik(eps, sigma2, params) -> total log-likelihood (float)
  - quantile(alpha, params)     -> alpha-quantile of the STANDARDIZED dist
The quantile feeds the VaR computation in Phase 2.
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
    TODO(impl): implement with scipy.special.gammaln; guard nu > 2.
    """
    raise NotImplementedError


def normal_quantile(alpha: float) -> float:
    """alpha-quantile of N(0,1)."""
    return float(stats.norm.ppf(alpha))


def student_t_quantile(alpha: float, nu: float) -> float:
    """alpha-quantile of the standardized (unit-variance) Student-t.

    TODO(impl): scipy's t.ppf gives the unscaled t; rescale by sqrt((nu-2)/nu).
    """
    raise NotImplementedError
