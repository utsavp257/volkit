"""Numba-accelerated conditional-variance recursions.

These are the hot loops. Each takes parameters + the innovation series and
returns the conditional variance path sigma2[t]. sigma2[0] is seeded with the
pre-sample variance passed in as `backcast` (an EWMA of early squared residuals
— see `volkit.estimation.backcast`).

IMPORTANT: keep these as plain @njit functions taking/returning ndarrays so they
can be unit-tested against a pure-Python reference implementation.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def garch_recursion(omega: float, alpha: float, beta: float,
                    eps: np.ndarray, backcast: float) -> np.ndarray:
    """sigma2[t] = omega + alpha*eps[t-1]^2 + beta*sigma2[t-1]."""
    n = eps.shape[0]
    sigma2 = np.empty(n)
    sigma2[0] = backcast
    for t in range(1, n):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


@njit(cache=True)
def gjr_recursion(omega: float, alpha: float, gamma: float, beta: float,
                  eps: np.ndarray, backcast: float) -> np.ndarray:
    """sigma2[t] = omega + (alpha + gamma*1[eps<0])*eps[t-1]^2 + beta*sigma2[t-1]."""
    n = eps.shape[0]
    sigma2 = np.empty(n)
    sigma2[0] = backcast
    for t in range(1, n):
        shock = eps[t - 1] ** 2
        lev = gamma * shock if eps[t - 1] < 0.0 else 0.0
        sigma2[t] = omega + alpha * shock + lev + beta * sigma2[t - 1]
    return sigma2


@njit(cache=True, error_model="numpy")
def egarch_recursion(omega: float, alpha: float, gamma: float, beta: float,
                     eps: np.ndarray, backcast: float, e_abs_z: float) -> np.ndarray:
    """ln sigma2[t] = omega + alpha*(|z|-E|z|) + gamma*z + beta*ln sigma2[t-1].

    Works in log-variance so no positivity constraint is needed. `e_abs_z` is
    E|z| under the assumed innovation distribution (sqrt(2/pi) for Gaussian).

    Uses ``error_model="numpy"`` so that, when the optimizer probes extreme
    parameters and the log-variance underflows, ``z = eps/sqrt(exp(ln s2))``
    yields ``inf`` rather than raising; the estimation objective then rejects
    the non-finite variance path with its finite penalty.
    """
    n = eps.shape[0]
    log_sigma2 = np.empty(n)
    log_sigma2[0] = np.log(backcast)
    for t in range(1, n):
        z = eps[t - 1] / np.sqrt(np.exp(log_sigma2[t - 1]))
        log_sigma2[t] = (omega + alpha * (abs(z) - e_abs_z)
                         + gamma * z + beta * log_sigma2[t - 1])
    return np.exp(log_sigma2)
