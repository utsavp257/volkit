"""VaR backtests: Kupiec (unconditional) and Christoffersen (conditional).

A "hit" (violation) on day t is 1 when the realized loss exceeded the VaR
forecast for t. For a correct VaR at level ``p`` the hit sequence should be
Bernoulli(``p``) and serially independent. The two likelihood-ratio tests below
check the rate (Kupiec) and the rate-plus-independence (Christoffersen).

``scipy.special.xlogy(x, y) = x*log(y)`` with ``xlogy(0, 0) = 0`` is used so the
boundary cases (zero violations, no transitions of a given type) stay finite.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special, stats


@dataclass
class BacktestResult:
    n_obs: int
    n_violations: int
    expected: float
    kupiec_stat: float
    kupiec_pvalue: float
    christoffersen_stat: float
    christoffersen_pvalue: float


def kupiec_pof(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Kupiec proportion-of-failures (unconditional coverage) LR test, ~ chi2(1).

    ``LR_uc = -2 [ (N-x)ln(1-p) + x ln p - (N-x)ln(1-pi) - x ln pi ]`` with
    ``pi = x/N``. Tests whether the violation rate equals the nominal ``p``.
    """
    hits = np.asarray(hits)
    n = hits.size
    x = int(hits.sum())
    pi = x / n
    ll_null = special.xlogy(n - x, 1.0 - p) + special.xlogy(x, p)
    ll_alt = special.xlogy(n - x, 1.0 - pi) + special.xlogy(x, pi)
    stat = -2.0 * (ll_null - ll_alt)
    stat = max(float(stat), 0.0)
    return stat, float(stats.chi2.sf(stat, 1))


def christoffersen_independence(hits: np.ndarray) -> tuple[float, float]:
    """Christoffersen Markov-independence LR test, ~ chi2(1).

    Tests whether a violation today is independent of a violation yesterday
    (no clustering). Returns ``(stat, pvalue)``.
    """
    hits = np.asarray(hits).astype(int)
    prev, curr = hits[:-1], hits[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    ll_null = special.xlogy(n00 + n10, 1.0 - pi) + special.xlogy(n01 + n11, pi)
    ll_alt = (
        special.xlogy(n00, 1.0 - pi01) + special.xlogy(n01, pi01)
        + special.xlogy(n10, 1.0 - pi11) + special.xlogy(n11, pi11)
    )
    stat = -2.0 * (ll_null - ll_alt)
    stat = max(float(stat), 0.0)
    return stat, float(stats.chi2.sf(stat, 1))


def christoffersen_cc(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Christoffersen conditional-coverage LR test, ~ chi2(2).

    ``LR_cc = LR_uc + LR_ind``: joint test of correct coverage *and*
    independence of violations.
    """
    uc, _ = kupiec_pof(hits, p)
    ind, _ = christoffersen_independence(hits)
    stat = uc + ind
    return float(stat), float(stats.chi2.sf(stat, 2))


def run_backtest(hits: np.ndarray, p: float) -> BacktestResult:
    """Assemble Kupiec and Christoffersen into a :class:`BacktestResult`."""
    hits = np.asarray(hits)
    n = hits.size
    x = int(hits.sum())
    k_stat, k_p = kupiec_pof(hits, p)
    c_stat, c_p = christoffersen_cc(hits, p)
    return BacktestResult(
        n_obs=n,
        n_violations=x,
        expected=n * p,
        kupiec_stat=k_stat,
        kupiec_pvalue=k_p,
        christoffersen_stat=c_stat,
        christoffersen_pvalue=c_p,
    )
