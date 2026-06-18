"""Parameter-transform round trips and warm-start robustness at boundaries."""
import numpy as np
import pytest

from volkit import EGARCH, GARCH, GJRGARCH
from volkit.estimation import inverse_transform, transform_params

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
