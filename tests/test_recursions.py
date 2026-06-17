"""The Numba recursions must match a pure-Python reference exactly."""
import numpy as np

from volkit.recursions import garch_recursion, gjr_recursion, egarch_recursion


def _ref_garch(omega, alpha, beta, eps, backcast):
    sigma2 = np.empty_like(eps)
    sigma2[0] = backcast
    for t in range(1, len(eps)):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def _ref_gjr(omega, alpha, gamma, beta, eps, backcast):
    sigma2 = np.empty_like(eps)
    sigma2[0] = backcast
    for t in range(1, len(eps)):
        shock = eps[t - 1] ** 2
        lev = gamma * shock if eps[t - 1] < 0.0 else 0.0
        sigma2[t] = omega + alpha * shock + lev + beta * sigma2[t - 1]
    return sigma2


def _ref_egarch(omega, alpha, gamma, beta, eps, backcast, e_abs_z):
    log_s2 = np.empty_like(eps)
    log_s2[0] = np.log(backcast)
    for t in range(1, len(eps)):
        z = eps[t - 1] / np.sqrt(np.exp(log_s2[t - 1]))
        log_s2[t] = (omega + alpha * (abs(z) - e_abs_z)
                     + gamma * z + beta * log_s2[t - 1])
    return np.exp(log_s2)


def test_garch_recursion_matches_reference():
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(500)
    args = (0.02, 0.05, 0.92, eps, eps.var())
    np.testing.assert_allclose(garch_recursion(*args), _ref_garch(*args), rtol=1e-12)


def test_gjr_recursion_matches_reference():
    rng = np.random.default_rng(1)
    eps = rng.standard_normal(500)
    args = (0.02, 0.03, 0.06, 0.90, eps, eps.var())
    np.testing.assert_allclose(gjr_recursion(*args), _ref_gjr(*args), rtol=1e-12)


def test_egarch_recursion_matches_reference():
    rng = np.random.default_rng(2)
    eps = rng.standard_normal(500)
    e_abs_z = np.sqrt(2.0 / np.pi)
    args = (-0.05, 0.10, -0.08, 0.97, eps, eps.var(), e_abs_z)
    np.testing.assert_allclose(
        egarch_recursion(*args), _ref_egarch(*args), rtol=1e-12
    )
