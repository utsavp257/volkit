"""Smoke tests for the public API surface."""
import numpy as np
import pytest

from volkit import EGARCH, GARCH, GJRGARCH


def test_param_names():
    assert GARCH(1, 1).param_names == ["omega", "alpha", "beta"]
    assert GARCH(1, 1, dist="t").param_names[-1] == "nu"
    assert "gamma" in GJRGARCH().param_names
    assert "gamma" in EGARCH().param_names


def _returns(seed=0, n=1500):
    # cheap heteroskedastic-ish series; enough to exercise every code path
    rng = np.random.default_rng(seed)
    eps = np.empty(n)
    s2 = 1.0
    for t in range(n):
        s2 = 0.05 + 0.07 * (eps[t - 1] ** 2 if t else 0.0) + 0.90 * s2
        eps[t] = np.sqrt(s2) * rng.standard_normal()
    return eps


@pytest.mark.filterwarnings("ignore::UserWarning")  # boundary/conditioning on a tiny series
@pytest.mark.parametrize("model", [GARCH, GJRGARCH, EGARCH])
@pytest.mark.parametrize("dist", ["normal", "t", "skewt"])
def test_fit_runs_and_reports(model, dist):
    r = _returns()
    res = model(dist=dist) if model is not GARCH else GARCH(1, 1, dist=dist)
    res = res.fit(r)

    # every estimated parameter present and finite
    for name in res.params:
        assert np.isfinite(res.params[name])
    if dist in ("t", "skewt"):
        assert res.params["nu"] > 2.0
    if dist == "skewt":
        assert abs(res.params["lambda"]) < 1.0

    # reporting helpers don't blow up
    assert np.isfinite(res.aic()) and np.isfinite(res.bic())
    assert 0.0 < res.persistence() < 1.0
    assert res.conditional_volatility.shape == r.shape
    assert res.forecast(5).shape == (5,)
    assert isinstance(res.summary(), str)
