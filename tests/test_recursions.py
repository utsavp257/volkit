"""The Numba recursions must match a pure-Python reference exactly."""
import numpy as np

from volkit.recursions import garch_recursion


def _ref_garch(omega, alpha, beta, eps, backcast):
    sigma2 = np.empty_like(eps)
    sigma2[0] = backcast
    for t in range(1, len(eps)):
        sigma2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
    return sigma2


def test_garch_recursion_matches_reference():
    rng = np.random.default_rng(0)
    eps = rng.standard_normal(500)
    args = (0.02, 0.05, 0.92, eps, eps.var())
    np.testing.assert_allclose(garch_recursion(*args), _ref_garch(*args), rtol=1e-12)
