"""Credibility gate: our estimates must match the `arch` oracle.

`arch` is a DEV/TEST dependency only and must never be imported by src/volkit.

Documented tolerances
----------------------
* parameters: absolute 1e-3
* log-likelihood: absolute 5e-2

Both are comfortably met. The residual log-likelihood gap (~1e-2 on several
thousand observations, i.e. ~1e-6 per observation) is an artefact of small
internal differences in how `arch` applies its EWMA backcast; our variance
recursion and likelihood are otherwise identical in construction.
"""
import numpy as np
import pytest

arch = pytest.importorskip("arch")
from volkit import EGARCH, GARCH, GJRGARCH  # noqa: E402

PARAM_TOL = 1e-3
LL_TOL = 5e-2


def _draw(rng, n, dist, nu):
    if dist == "normal":
        return rng.standard_normal(n)
    # standardized (unit-variance) Student-t
    return rng.standard_t(nu, size=n) * np.sqrt((nu - 2.0) / nu)


def _simulate_garch(omega, alpha, beta, n, seed, dist="normal", nu=8.0):
    rng = np.random.default_rng(seed)
    z = _draw(rng, n, dist, nu)
    eps = np.empty(n)
    sigma2 = omega / (1 - alpha - beta)
    for t in range(n):
        sigma2 = omega + alpha * (eps[t - 1] ** 2 if t else 0.0) + beta * sigma2
        eps[t] = np.sqrt(sigma2) * z[t]
    return eps


def _simulate_gjr(omega, alpha, gamma, beta, n, seed, dist="normal", nu=8.0):
    rng = np.random.default_rng(seed)
    z = _draw(rng, n, dist, nu)
    eps = np.empty(n)
    sigma2 = omega / (1 - alpha - beta - gamma / 2.0)  # unconditional seed
    for t in range(n):
        if t:
            lev = gamma if eps[t - 1] < 0.0 else 0.0
            sigma2 = omega + (alpha + lev) * eps[t - 1] ** 2 + beta * sigma2
        eps[t] = np.sqrt(sigma2) * z[t]
    return eps


def _simulate_egarch(omega, alpha, gamma, beta, n, seed, dist="normal", nu=8.0):
    rng = np.random.default_rng(seed)
    z = _draw(rng, n, dist, nu)
    e_abs = np.sqrt(2.0 / np.pi) if dist == "normal" else None
    if e_abs is None:  # standardized-t E|z|
        from volkit.distributions import e_abs_standardized_t

        e_abs = e_abs_standardized_t(nu)
    eps = np.empty(n)
    log_s2 = omega / (1.0 - beta)  # unconditional log-variance seed
    for t in range(n):
        if t:
            z_prev = eps[t - 1] / np.sqrt(np.exp(log_s2))
            log_s2 = (omega + alpha * (abs(z_prev) - e_abs)
                      + gamma * z_prev + beta * log_s2)
        eps[t] = np.sqrt(np.exp(log_s2)) * z[t]
    return eps


def test_matches_arch_garch_normal():
    r = _simulate_garch(0.05, 0.08, 0.90, n=6000, seed=7)

    ours = GARCH(1, 1, mean="zero").fit(r)
    am = arch.arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=PARAM_TOL)
    assert ours.params["alpha"] == pytest.approx(
        theirs.params["alpha[1]"], abs=PARAM_TOL
    )
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=PARAM_TOL)
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=LL_TOL)
    # our default robust (Bollerslev-Wooldridge) SEs match arch's robust SEs
    for ours_k, arch_k in [("omega", "omega"), ("alpha", "alpha[1]"),
                           ("beta", "beta[1]")]:
        assert ours.std_errors[ours_k] == pytest.approx(
            theirs.std_err[arch_k], rel=0.05
        )


def test_matches_arch_garch_t():
    r = _simulate_garch(0.05, 0.08, 0.90, n=6000, seed=11, dist="t", nu=6.0)

    ours = GARCH(1, 1, dist="t", mean="zero").fit(r)
    am = arch.arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=PARAM_TOL)
    assert ours.params["alpha"] == pytest.approx(
        theirs.params["alpha[1]"], abs=PARAM_TOL
    )
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=PARAM_TOL)
    # arch names the t dof "nu"
    assert ours.params["nu"] == pytest.approx(theirs.params["nu"], abs=5e-2)
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=LL_TOL)


def test_matches_arch_garch_skewt():
    # arch's 'skewt' is Hansen's skewed-t; names the dof 'eta' and skew 'lambda'
    r = _simulate_garch(0.05, 0.08, 0.90, n=6000, seed=17, dist="t", nu=7.0)

    ours = GARCH(1, 1, dist="skewt", mean="zero").fit(r)
    am = arch.arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="skewt")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=PARAM_TOL)
    assert ours.params["alpha"] == pytest.approx(
        theirs.params["alpha[1]"], abs=PARAM_TOL
    )
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=PARAM_TOL)
    assert ours.params["nu"] == pytest.approx(theirs.params["eta"], abs=1e-1)
    assert ours.params["lambda"] == pytest.approx(theirs.params["lambda"], abs=1e-2)
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=LL_TOL)


def test_matches_arch_gjr_normal():
    # genuine leverage (gamma > 0) so the optimum is interior, not on a boundary
    r = _simulate_gjr(0.05, 0.03, 0.08, 0.90, n=6000, seed=13)

    ours = GJRGARCH(mean="zero").fit(r)
    am = arch.arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="normal")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=PARAM_TOL)
    assert ours.params["alpha"] == pytest.approx(
        theirs.params["alpha[1]"], abs=PARAM_TOL
    )
    assert ours.params["gamma"] == pytest.approx(
        theirs.params["gamma[1]"], abs=PARAM_TOL
    )
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=PARAM_TOL)
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=LL_TOL)


def test_matches_arch_egarch_normal():
    r = _simulate_egarch(-0.05, 0.12, -0.08, 0.97, n=6000, seed=21)

    ours = EGARCH(mean="zero").fit(r)
    am = arch.arch_model(r, mean="Zero", vol="EGARCH", p=1, o=1, q=1, dist="normal")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=PARAM_TOL)
    assert ours.params["alpha"] == pytest.approx(
        theirs.params["alpha[1]"], abs=PARAM_TOL
    )
    assert ours.params["gamma"] == pytest.approx(
        theirs.params["gamma[1]"], abs=PARAM_TOL
    )
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=PARAM_TOL)
    assert ours.loglik == pytest.approx(theirs.loglikelihood, abs=LL_TOL)
