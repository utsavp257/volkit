"""Backtest statistics validated against hand-computed examples."""
import numpy as np
import pytest

from volkit.risk.backtests import (
    christoffersen_cc,
    christoffersen_independence,
    kupiec_pof,
    run_backtest,
)


def test_kupiec_no_violations_is_well_defined():
    hits = np.zeros(250, dtype=int)
    stat, pval = kupiec_pof(hits, p=0.05)
    # closed form: -2 * N * ln(1-p) = -2 * 250 * ln(0.95)
    assert stat == pytest.approx(-2 * 250 * np.log(0.95), abs=1e-9)
    assert np.isfinite(stat) and 0.0 <= pval <= 1.0


def test_kupiec_exact_value():
    # N=1000, x=100, p=0.05  ->  LR_uc = 41.3084 (hand-computed)
    hits = np.zeros(1000, dtype=int)
    hits[:100] = 1
    stat, pval = kupiec_pof(hits, 0.05)
    assert stat == pytest.approx(41.3084, abs=1e-3)
    assert pval < 1e-9


def test_kupiec_perfect_coverage_is_zero():
    # exactly the nominal rate -> no evidence against H0
    hits = np.zeros(1000, dtype=int)
    hits[:50] = 1
    stat, pval = kupiec_pof(hits, 0.05)
    assert stat == pytest.approx(0.0, abs=1e-9)
    assert pval == pytest.approx(1.0, abs=1e-9)


def test_christoffersen_independence_alternating():
    # perfectly alternating hits maximally violate independence
    # hand-computed LR_ind = 9.5607 for [0,1,0,1,0,1,0,1]
    hits = np.array([0, 1] * 4)
    stat, pval = christoffersen_independence(hits)
    assert stat == pytest.approx(9.5607, abs=1e-3)
    assert pval < 0.01


def test_well_calibrated_iid_passes_both():
    rng = np.random.default_rng(1)
    hits = (rng.random(5000) < 0.05).astype(int)
    r = run_backtest(hits, 0.05)
    assert r.kupiec_pvalue > 0.05
    assert r.christoffersen_pvalue > 0.05
    assert abs(r.n_violations - r.expected) < 4 * np.sqrt(r.expected)


def test_clustered_violations_fail_christoffersen():
    # a single long burst of violations: correct count, wrong dynamics
    hits = np.zeros(1000, dtype=int)
    hits[100:150] = 1  # 50 violations, all consecutive
    _, cc_p = christoffersen_cc(hits, 0.05)
    assert cc_p < 0.05
