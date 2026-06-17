"""Simulate from known parameters, estimate, and check recovery.

This is the core correctness test that does NOT depend on `arch`.
"""
import numpy as np
import pytest

from volkit import GARCH


@pytest.mark.skip(reason="enable once estimation.fit_mle is implemented (M2)")
def test_recovers_known_garch_params():
    rng = np.random.default_rng(42)
    omega, alpha, beta = 0.02, 0.05, 0.93
    n = 20_000
    eps = np.empty(n)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(n):
        sigma2 = omega + alpha * (eps[t - 1] ** 2 if t else 0.0) + beta * sigma2
        eps[t] = np.sqrt(sigma2) * rng.standard_normal()

    res = GARCH(1, 1).fit(eps)
    assert res.params["alpha"] == pytest.approx(alpha, abs=0.02)
    assert res.params["beta"] == pytest.approx(beta, abs=0.02)
