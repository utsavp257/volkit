"""Innovation distributions: per-observation log-likelihood and quantiles.

Each distribution provides:
  - loglik(eps, sigma2, ...)  -> total log-likelihood (float)
  - quantile(alpha, ...)      -> alpha-quantile of the STANDARDIZED dist
The quantile feeds the VaR computation in :mod:`volkit.risk.var`.

All Student-t machinery uses the **standardized** t: the unit-variance
reparameterization with nu > 2 degrees of freedom, so that the conditional
variance is carried entirely by sigma2 (not by the distribution's own scale).
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats


def normal_loglik_obs(eps: np.ndarray, sigma2: np.ndarray) -> np.ndarray:
    """Per-observation Gaussian log-likelihood contributions."""
    return -0.5 * (np.log(2 * np.pi) + np.log(sigma2) + eps ** 2 / sigma2)


def normal_loglik(eps: np.ndarray, sigma2: np.ndarray) -> float:
    """ell = -0.5 * sum[ ln(2pi) + ln sigma2 + eps^2/sigma2 ]."""
    return float(np.sum(normal_loglik_obs(eps, sigma2)))


def student_t_loglik_obs(eps: np.ndarray, sigma2: np.ndarray, nu: float) -> np.ndarray:
    """Per-observation standardized Student-t log-likelihood contributions."""
    const = (
        special.gammaln((nu + 1.0) / 2.0)
        - special.gammaln(nu / 2.0)
        - 0.5 * np.log(np.pi * (nu - 2.0))
    )
    z2 = eps ** 2 / sigma2
    return const - 0.5 * np.log(sigma2) - (nu + 1.0) / 2.0 * np.log1p(z2 / (nu - 2.0))


def student_t_loglik(eps: np.ndarray, sigma2: np.ndarray, nu: float) -> float:
    """Standardized Student-t (nu > 2), scaled so Var(z) = 1.

    ell = sum[ lnGamma((nu+1)/2) - lnGamma(nu/2) - 0.5 ln(pi (nu-2))
               - 0.5 ln sigma2 - (nu+1)/2 * ln(1 + eps^2/(sigma2 (nu-2))) ]
    """
    if nu <= 2.0:
        return -np.inf
    return float(np.sum(student_t_loglik_obs(eps, sigma2, nu)))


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


def _hansen_constants(nu: float, lam: float):
    """(a, b, c) constants for Hansen's (1994) standardized skewed-t."""
    c = np.exp(special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0)) / np.sqrt(
        np.pi * (nu - 2.0)
    )
    a = 4.0 * lam * c * (nu - 2.0) / (nu - 1.0)
    b = np.sqrt(1.0 + 3.0 * lam ** 2 - a ** 2)
    return a, b, c


def skewt_loglik_obs(
    eps: np.ndarray, sigma2: np.ndarray, nu: float, lam: float
) -> np.ndarray:
    """Per-observation Hansen skewed-t log-likelihood contributions."""
    a, b, c = _hansen_constants(nu, lam)
    z = eps / np.sqrt(sigma2)
    denom = np.where(z < -a / b, 1.0 - lam, 1.0 + lam)
    kernel = ((b * z + a) / denom) ** 2 / (nu - 2.0)
    log_g = np.log(b) + np.log(c) - (nu + 1.0) / 2.0 * np.log1p(kernel)
    return log_g - 0.5 * np.log(sigma2)


def skewt_loglik(eps: np.ndarray, sigma2: np.ndarray, nu: float, lam: float) -> float:
    """Hansen (1994) standardized skewed-t log-likelihood (nu > 2, |lam| < 1).

    The standardized density has mean 0 and variance 1 by construction, so the
    conditional variance is carried entirely by ``sigma2``. ``lam < 0`` encodes
    the negative skew typical of equity returns (a fatter left tail).
    """
    if nu <= 2.0 or abs(lam) >= 1.0:
        return -np.inf
    return float(np.sum(skewt_loglik_obs(eps, sigma2, nu, lam)))


def skewt_quantile(alpha: float, nu: float, lam: float) -> float:
    """alpha-quantile of the standardized Hansen skewed-t (inverse CDF).

    Each tail is a rescaled Student-t, so the quantile is built from the
    textbook ``t.ppf`` (Jondeau & Rockinger 2003 form).
    """
    if nu <= 2.0 or abs(lam) >= 1.0:
        raise ValueError("skewed-t requires nu > 2 and |lambda| < 1")
    a, b, _ = _hansen_constants(nu, lam)
    scale = np.sqrt((nu - 2.0) / nu)  # textbook-t -> unit variance
    if alpha < (1.0 - lam) / 2.0:
        inner = stats.t.ppf(alpha / (1.0 - lam), nu)
        z = ((1.0 - lam) * scale * inner - a) / b
    else:
        p = 0.5 + (alpha - (1.0 - lam) / 2.0) / (1.0 + lam)
        inner = stats.t.ppf(p, nu)
        z = ((1.0 + lam) * scale * inner - a) / b
    return float(z)


def skewt_rvs(size, nu: float, lam: float, rng) -> np.ndarray:
    """Draw ``size`` samples from the standardized Hansen skewed-t.

    Inverse-CDF sampling (vectorized): ``z = Q(U)`` for ``U ~ Uniform(0, 1)``,
    reusing the piecewise quantile construction. Used to simulate EGARCH
    variance forecasts under skewed-t innovations.
    """
    if nu <= 2.0 or abs(lam) >= 1.0:
        raise ValueError("skewed-t requires nu > 2 and |lambda| < 1")
    a, b, _ = _hansen_constants(nu, lam)
    scale = np.sqrt((nu - 2.0) / nu)
    u = rng.random(size)
    left = u < (1.0 - lam) / 2.0
    out = np.empty_like(u)
    ul = u[left] / (1.0 - lam)
    out[left] = ((1.0 - lam) * scale * stats.t.ppf(ul, nu) - a) / b
    ur = 0.5 + (u[~left] - (1.0 - lam) / 2.0) / (1.0 + lam)
    out[~left] = ((1.0 + lam) * scale * stats.t.ppf(ur, nu) - a) / b
    return out


def e_abs_skewt(nu: float, lam: float) -> float:
    """E|z| for the standardized skewed-t (numeric; used by EGARCH)."""
    from scipy import integrate

    a, b, c = _hansen_constants(nu, lam)

    def pdf(z):
        denom = (1.0 - lam) if z < -a / b else (1.0 + lam)
        kernel = ((b * z + a) / denom) ** 2 / (nu - 2.0)
        return b * c * (1.0 + kernel) ** (-(nu + 1.0) / 2.0)

    val, _ = integrate.quad(lambda z: abs(z) * pdf(z), -np.inf, np.inf, limit=200)
    return float(val)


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
