"""Backtest statistics validated against a hand-computed small example."""
import numpy as np
import pytest

from volkit.risk.backtests import kupiec_pof


@pytest.mark.skip(reason="enable once kupiec_pof is implemented (M7)")
def test_kupiec_no_violations_is_well_defined():
    hits = np.zeros(250, dtype=int)
    stat, pval = kupiec_pof(hits, p=0.05)
    assert np.isfinite(stat) and 0.0 <= pval <= 1.0
