"""Simulate from known parameters, estimate, and check recovery.

This is the core correctness test that does NOT depend on `arch`.
"""
import numpy as np
import pytest

from volkit import GARCH


def _simulate_garch(omega, alpha, beta, n, seed):
    rng = np.random.default_rng(seed)
    eps = np.empty(n)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(n):
        sigma2 = omega + alpha * (eps[t - 1] ** 2 if t else 0.0) + beta * sigma2
        eps[t] = np.sqrt(sigma2) * rng.standard_normal()
    return eps


def test_recovers_known_garch_params():
    omega, alpha, beta = 0.02, 0.05, 0.93
    eps = _simulate_garch(omega, alpha, beta, n=20_000, seed=42)

    res = GARCH(1, 1, mean="zero").fit(eps)
    assert res._fit.converged
    assert res.params["alpha"] == pytest.approx(alpha, abs=0.02)
    assert res.params["beta"] == pytest.approx(beta, abs=0.02)
    # persistence should land near the true 0.98
    assert res.persistence() == pytest.approx(alpha + beta, abs=0.02)
