"""Smoke tests for the public API surface."""
from volkit import GARCH, GJRGARCH, EGARCH


def test_param_names():
    assert GARCH(1, 1).param_names == ["omega", "alpha", "beta"]
    assert GARCH(1, 1, dist="t").param_names[-1] == "nu"
    assert "gamma" in GJRGARCH().param_names
    assert "gamma" in EGARCH().param_names
