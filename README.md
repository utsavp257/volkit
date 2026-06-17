# volkit

A from-scratch implementation of GARCH-family volatility models and a
GARCH-based Value-at-Risk / Expected-Shortfall backtesting engine.

The estimators (log-likelihood and constrained optimization) are implemented by
hand and validated against the `arch` library in the test suite. `arch` is used
**only** as a testing oracle — it is never imported by library code.

## What's here

- **GARCH(1,1), GJR-GARCH, EGARCH** estimation via maximum likelihood, with
  Gaussian and standardized Student-t innovations.
- Numba-accelerated variance recursions; constrained optimization via
  reparameterization; standard errors from the numerical Hessian.
- **Risk engine:** rolling out-of-sample VaR/ES with Kupiec and Christoffersen
  backtests, benchmarked against historical-simulation and EWMA (RiskMetrics).

## Quickstart

```bash
pip install -e ".[data,plot,dev]"

# Fit a model from the CLI
volkit fit --ticker SPY --model gjr --dist t --start 2004-01-01

# Reproduce the conditional-volatility figure
python examples/fit_sp500.py

# Run the rolling VaR backtest and comparison table
python examples/var_backtest.py
```

```python
from volkit import GARCH
from volkit.data import load_returns

r = load_returns("^GSPC", start="2004-01-01")
res = GARCH(p=1, q=1, dist="t").fit(r)
print(res.summary())
fc = res.forecast(horizon=10)   # 10-day-ahead variance forecast
```

## Headline results

<!-- TODO(implementer): drop in the conditional-vol figure and the backtest
     comparison table here once M5/M8 are done. This is the part recruiters read. -->

| Model            | 5% VaR violations (exp.) | Kupiec p | Christoffersen p |
|------------------|--------------------------|----------|------------------|
| GARCH-t          | _fill in_                | _fill_   | _fill_           |
| EWMA (RiskMetrics)| _fill in_               | _fill_   | _fill_           |
| Historical sim   | _fill in_                | _fill_   | _fill_           |

## Development

```bash
pip install -e ".[dev]"
pytest -q
ruff check src tests
```

See `SCOPE.md` for the full build specification and milestone plan.
