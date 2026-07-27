"""VaR / ES closed forms: Monte-Carlo agreement and the Gaussian limit."""
import numpy as np
import pytest

from volkit.risk.es import es_normal, es_student_t
from volkit.risk.var import var_from_forecast


def test_var_es_normal_limit():
    # standardized-t with huge nu -> normal
    assert var_from_forecast(0.0, 1.0, 0.05, "t", nu=1e6) == pytest.approx(
        var_from_forecast(0.0, 1.0, 0.05, "normal"), abs=1e-3
    )
    assert es_student_t(0.0, 1.0, 0.05, nu=1e6) == pytest.approx(
        es_normal(0.0, 1.0, 0.05), abs=1e-3
    )


def test_es_exceeds_var():
    # ES is always at least as large a loss as VaR
    for dist, kw in [("normal", {}), ("t", {"nu": 5.0})]:
        v = var_from_forecast(0.05, 1.2, 0.01, dist, **kw)
        e = (es_normal(0.05, 1.2, 0.01) if dist == "normal"
             else es_student_t(0.05, 1.2, 0.01, 5.0))
        assert e > v


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_t_var_es_match_monte_carlo(alpha):
    mu, sigma, nu = 0.05, 1.3, 6.0
    rng = np.random.default_rng(0)
    z = rng.standard_t(nu, size=4_000_000) * np.sqrt((nu - 2) / nu)
    loss = -(mu + sigma * z)
    var_mc = np.quantile(loss, 1 - alpha)
    es_mc = loss[loss >= var_mc].mean()

    assert var_from_forecast(mu, sigma, alpha, "t", nu) == pytest.approx(
        var_mc, abs=0.02
    )
    assert es_student_t(mu, sigma, alpha, nu) == pytest.approx(es_mc, abs=0.02)
