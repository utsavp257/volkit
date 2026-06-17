"""VaR backtests: Kupiec (unconditional) and Christoffersen (conditional)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
    """Kupiec proportion-of-failures LR test, ~ chi2(1).

    hits: 0/1 array, 1 where realized loss exceeded VaR. p: nominal level.
    TODO(impl): LR_uc = -2 ln[ (1-p)^(N-x) p^x / ((1-pi)^(N-x) pi^x) ],
    pi = x/N; p-value from chi2(1). Guard x in {0, N}.
    """
    raise NotImplementedError


def christoffersen_cc(hits: np.ndarray, p: float) -> tuple[float, float]:
    """Christoffersen conditional-coverage LR test, ~ chi2(2).

    LR_cc = LR_uc + LR_ind, where LR_ind tests first-order Markov independence
    of the hit sequence (no clustering of violations).
    TODO(impl): build the 2x2 transition counts n_ij, form LR_ind, add LR_uc.
    """
    raise NotImplementedError


def run_backtest(hits: np.ndarray, p: float) -> BacktestResult:
    """Assemble both tests into a BacktestResult. TODO(impl)."""
    raise NotImplementedError
