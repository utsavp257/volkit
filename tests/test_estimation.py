"""Parameter-transform round trips, warm-start robustness, and standard errors."""
import numpy as np
import pytest

from volkit import EGARCH, GARCH, GJRGARCH
from volkit.estimation import inverse_transform, transform_params


def _garch_series(n=4000, seed=7, omega=0.05, alpha=0.10, beta=0.85):
    rng = np.random.default_rng(seed)
    eps = np.empty(n)
    s2 = omega / (1 - alpha - beta)
    for t in range(n):
        s2 = omega + alpha * (eps[t - 1] ** 2 if t else 0.0) + beta * s2
        eps[t] = np.sqrt(s2) * rng.standard_normal()
    return eps

CASES = [
    (GARCH(1, 1, mean="zero"), {"omega": 0.05, "alpha": 0.06, "beta": 0.90}),
    (GJRGARCH(mean="zero"),
     {"omega": 0.04, "alpha": 0.03, "gamma": 0.08, "beta": 0.88}),
    (EGARCH(mean="zero"),
     {"omega": -0.05, "alpha": 0.12, "gamma": -0.08, "beta": 0.97}),
    (GARCH(1, 1, dist="t", mean="zero"),
     {"omega": 0.05, "alpha": 0.06, "beta": 0.90, "nu": 7.0}),
    (GARCH(1, 1, dist="skewt", mean="zero"),
     {"omega": 0.05, "alpha": 0.06, "beta": 0.90, "nu": 7.0, "lambda": -0.2}),
]


@pytest.mark.parametrize("spec,params", CASES)
def test_transform_round_trip(spec, params):
    theta = inverse_transform(params, spec)
    back = transform_params(theta, spec)
    for k, v in params.items():
        assert back[k] == pytest.approx(v, rel=1e-6, abs=1e-8)


def test_gjr_boundary_warm_start_is_finite():
    # alpha pinned at the constraint boundary (the real-data failure mode)
    spec = GJRGARCH(mean="zero")
    params = {"omega": 0.04, "alpha": 0.0, "gamma": 0.10, "beta": 0.90}
    theta = inverse_transform(params, spec)
    assert np.all(np.isfinite(theta))


def test_egarch_and_skewt_boundaries_are_finite():
    spec = EGARCH(dist="skewt", mean="zero")
    params = {"omega": -0.05, "alpha": 0.1, "gamma": -0.05,
              "beta": 1.0, "nu": 2.0, "lambda": 1.0}  # all on the boundary
    theta = inverse_transform(params, spec)
    assert np.all(np.isfinite(theta))


def test_robust_and_hessian_se_finite_and_differ():
    r = _garch_series()
    rob = GARCH(1, 1, mean="zero").fit(r, cov_type="robust")
    hes = GARCH(1, 1, mean="zero").fit(r, cov_type="hessian")
    for k in ("omega", "alpha", "beta"):
        assert np.isfinite(rob.std_errors[k]) and rob.std_errors[k] > 0
        assert np.isfinite(hes.std_errors[k]) and hes.std_errors[k] > 0
    # robust (sandwich) and naive (inverse-Hessian) SEs should not be identical
    assert any(
        abs(rob.std_errors[k] - hes.std_errors[k]) > 1e-6
        for k in ("omega", "alpha", "beta")
    )


def test_invalid_cov_type_raises():
    r = _garch_series(n=1000)
    with pytest.raises(ValueError):
        GARCH(1, 1, mean="zero").fit(r, cov_type="bogus")


def test_boundary_parameter_se_is_nan():
    # iid noise -> no ARCH structure -> alpha pinned at its zero boundary
    rng = np.random.default_rng(0)
    r = rng.standard_normal(3000) * 1.2
    with pytest.warns(UserWarning, match="constraint boundary"):
        res = GARCH(1, 1, mean="zero").fit(r)
    assert np.isnan(res.std_errors["alpha"])
    assert np.isfinite(res.std_errors["omega"])
