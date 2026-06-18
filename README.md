# volkit

A from-scratch implementation of GARCH-family volatility models and a
GARCH-based Value-at-Risk / Expected-Shortfall backtesting engine.

The estimators (log-likelihood and constrained optimization) are implemented by
hand and validated against the `arch` library in the test suite. `arch` is used
**only** as a testing oracle — it is never imported by library code.

## What's here

- **GARCH(1,1), GJR-GARCH, EGARCH** estimation via maximum likelihood, with
  Gaussian, standardized Student-t, and **Hansen (1994) skewed-t** innovations.
- Numba-accelerated variance recursions; constrained optimization via
  unconstrained reparameterization; standard errors from the numerical Hessian
  (delta-method through the transform).
- Forecasting (analytic for GARCH/GJR, simulated for EGARCH), AIC/BIC,
  persistence/half-life, Ljung–Box diagnostics on z and z².
- **Risk engine:** rolling out-of-sample VaR/ES with Kupiec and Christoffersen
  backtests, benchmarked against historical-simulation and EWMA (RiskMetrics).
- Every estimator is validated against `arch` to ≤1e-3 on parameters.

## Quickstart

```bash
pip install -e ".[data,plot,dev]"

# Fit a model from the CLI
volkit fit --ticker SPY --model gjr --dist t --start 2004-01-01

# Rolling VaR backtest from the CLI
volkit backtest --ticker SPY --model garch --dist skewt --alpha 0.05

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

Conditional volatility for the S&P 500 (`^GSPC`), GARCH-t / GJR-t / EGARCH-t,
with the 2008 and 2020 crises shaded — `python examples/fit_sp500.py`:

![Conditional volatility](docs/cond_vol.png)

EGARCH-t fits best by AIC; the leverage effect is strongly significant
(GJR γ ≈ 0.22, EGARCH γ ≈ −0.17) and the innovations are fat-tailed (ν ≈ 6).

### VaR backtest comparison

Rolling out-of-sample one-step VaR over **4,149 trading days** of `^GSPC`
(1,500-day trailing window, re-estimated every 10 days, zero conditional mean),
GARCH models vs. two cheap baselines — `python examples/var_backtest.py`:

**5% VaR**

| Model | violations (exp.) | Kupiec p | Christoffersen p | verdict |
|-------|-------------------|----------|------------------|---------|
| **GARCH-skewt** | 187 (207) | **0.139** | **0.159** | **PASS** |
| GARCH-t | 233 (207) | 0.074 | 0.203 | pass |
| EWMA (RiskMetrics) | 240 (207) | 0.024 | 0.065 | FAIL |
| Historical sim | 175 (207) | 0.018 | 0.000 | FAIL |

**1% VaR**

| Model | violations (exp.) | Kupiec p | Christoffersen p | verdict |
|-------|-------------------|----------|------------------|---------|
| **GARCH-skewt** | 42 (41) | **0.937** | **0.205** | **PASS** |
| GARCH-t | 58 (41) | 0.015 | 0.009 | FAIL |
| EWMA (RiskMetrics) | 100 (41) | 0.000 | 0.000 | FAIL |
| Historical sim | 42 (41) | 0.937 | 0.000 | FAIL |

**GARCH-skewt is the only model that passes both the Kupiec (unconditional
coverage) and Christoffersen (conditional coverage) tests at both the 5% and 1%
levels.** The baselines each fail somewhere: EWMA's thin Gaussian tails badly
under-estimate the 1% loss (2.4% realized violations), and historical
simulation reacts too slowly so its violations *cluster* in crises — it can hit
the right average count yet fail Christoffersen decisively (p ≈ 0.000).

Symmetric GARCH-t under-covers because daily equity returns are negatively
skewed (standardized-residual skew ≈ −0.66); the **Hansen (1994) skewed-t**
innovation closes that gap, which is what lifts GARCH-skewt over the line.

![VaR exceptions](docs/var_exceptions.png)

(p-values are from a single reproducible run; exact figures shift slightly with
the data vintage.)

## Development

```bash
pip install -e ".[dev]"
pytest -q                       # includes the arch oracle validation tests
ruff check src tests examples
```

The `arch` library is a **test-only** dependency: it is used as an oracle in
`tests/test_against_arch.py` and is never imported by `src/volkit/`.

See `SCOPE.md` for the full build specification and milestone plan.
