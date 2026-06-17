"""Credibility gate (M3): our estimates must match the `arch` oracle.

`arch` is a DEV/TEST dependency only and must never be imported by src/volkit.
"""
import numpy as np
import pytest

arch = pytest.importorskip("arch")
from volkit import GARCH  # noqa: E402


@pytest.mark.skip(reason="enable once Gaussian GARCH(1,1) MLE is implemented (M3)")
def test_matches_arch_on_simulated_series():
    rng = np.random.default_rng(7)
    r = rng.standard_normal(5000) * 1.2  # placeholder; use a real GARCH sim

    ours = GARCH(1, 1).fit(r)

    am = arch.arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal")
    theirs = am.fit(disp="off")

    assert ours.params["omega"] == pytest.approx(theirs.params["omega"], abs=1e-3)
    assert ours.params["alpha"] == pytest.approx(theirs.params["alpha[1]"], abs=1e-3)
    assert ours.params["beta"] == pytest.approx(theirs.params["beta[1]"], abs=1e-3)
