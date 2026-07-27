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
  unconstrained reparameterization; robust (Bollerslev-Wooldridge) standard
  errors by default, delta-method through the transform, with a
  Hessian-conditioning guard and constraint-boundary detection.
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

## Project layout

```
src/volkit/
├── data.py            # price fetch (yfinance->Stooq, cached) + percent log returns
├── recursions.py      # Numba @njit variance recursions: GARCH / GJR / EGARCH
├── distributions.py   # log-liks + quantiles: normal, Student-t, Hansen skewed-t
├── estimation.py      # parameter transforms, neg-log-lik, MLE driver, std errors
├── results.py         # GARCHResults: forecasts, AIC/BIC, persistence, Ljung-Box, summary
├── forecast.py        # shared variance forecasting: one-step + analytic/simulated term structure
├── cli.py             # `volkit fit` / `volkit backtest`
├── models/
│   ├── base.py        # BaseGARCH: shared fit(); each model is a thin spec
│   ├── garch.py       # GARCH(1,1)
│   ├── gjr.py         # GJR-GARCH(1,1,1)  (leverage)
│   └── egarch.py      # EGARCH(1,1)       (log-variance, asymmetric)
└── risk/
    ├── var.py         # one-step Value-at-Risk from a conditional forecast
    ├── es.py          # Expected Shortfall (normal / t / skewed-t)
    ├── backtests.py   # Kupiec POF, Christoffersen independence + conditional coverage
    ├── benchmarks.py  # historical-simulation VaR, EWMA (RiskMetrics) VaR
    └── engine.py      # rolling out-of-sample backtest loop + BacktestReport

examples/   fit_sp500.py (cond-vol figure)  ·  var_backtest.py (comparison + exceptions plot)
tests/      recursions · recovery · arch oracle · risk measures · backtests · benchmarks
```

A model is essentially a **spec** — its variance recursion, parameter names,
transform family (`garch`/`gjr`/`egarch`), and innovation distribution. The
heavy machinery (transforms, optimizer, standard errors) lives once in
`estimation.py` and is shared across all models.

## How it works (methodology)

**Data.** Adjusted-close prices → log returns `r_t = ln(P_t/P_{t-1})`, scaled to
**percent** (×100) to keep the optimizer well conditioned (this scales `omega`
by 100²). De-meaning is off by default; the models carry the mean themselves.

**Estimation by unconstrained reparameterization.** Rather than hand SciPy
explicit constraints, the optimizer works in an unconstrained space and the
parameters are mapped back so the constraints hold *by construction*:

- `omega > 0` via softplus (GARCH/GJR); free real for EGARCH (it works in
  log-variance).
- `alpha, beta ≥ 0` with `alpha + beta < 1` via a persistence × simplex-split
  map (GARCH); a 3-way softmax for GJR so `alpha + beta + gamma/2 < 1`.
- `|beta| < 1` via tanh (EGARCH).
- `nu > 2` via `2 + softplus`; skew `|lambda| < 1` via tanh; `mu` a free real.

The negative log-likelihood runs the Numba recursion, evaluates the distribution
log-likelihood, and returns a finite penalty on invalid regions so L-BFGS-B
steps away cleanly. Convergence is judged by the gradient at the optimum (not
just the solver's flag, which raises false alarms at flat optima).

**Standard errors** default to the **robust Bollerslev-Wooldridge sandwich**
`H⁻¹ (G'G) H⁻¹` (valid under distributional misspecification, matching `arch`),
with `cov_type="hessian"` available for the inverse observed information `H⁻¹`.
Both are pushed through the transform with the **delta method** so they are
reported in the natural parameter space. SEs are voided (NaN) with a warning
when the Hessian is ill-conditioned or a parameter sits on a constraint
boundary, where the asymptotic-normal SE does not hold.

**Backcast.** The recursion seed `sigma2[0]` uses a RiskMetrics-style EWMA of
early squared residuals (λ = 0.94) rather than a flat sample variance — this
matches the `arch` oracle and removes an otherwise O(1) offset in the
log-likelihood; the seed only perturbs the first few `sigma2[t]`.

**Innovations.** Gaussian and standardized (unit-variance) Student-t, plus the
**Hansen (1994) skewed-t** — a unit-variance density whose two halves are
rescaled t's, giving a fatter left tail for `lambda < 0`. Its quantile (for VaR)
is built from the textbook `t.ppf`; its `E|z|` (for EGARCH) and tail mean (for
ES) are integrated numerically. All three reduce to the symmetric/Gaussian cases
in the appropriate limits, which the tests check.

**Forecasting.** GARCH/GJR variance forecasts use the closed-form mean-reverting
recursion (toward `omega/(1−persistence)`); EGARCH has no closed form for the
variance *level*, so it is simulated.

**Risk measures.** `VaR_alpha = −(mu + sigma·q_alpha)` with `q_alpha` the
standardized-innovation quantile; ES is the conditional tail mean (closed form
for normal/t, numerical for skewed-t). Both are reported as positive losses.

**Rolling backtest protocol.** For each day we estimate on a trailing window
(default 1,500 days), re-estimating every `k` days and **warm-starting** the
optimizer from the previous fit (the standard-error Hessian is skipped here),
then produce the one-step VaR/ES for the next day and record whether it is
breached. VaR uses a **zero conditional mean** — the conventional, conservative
risk choice (we don't let an estimated drift shrink the loss forecast). The loop
counts non-converged re-estimations and surfaces them on the report, so a run
that quietly degrades is visible rather than silent.

**Backtests.** *Kupiec POF* (LR ~ χ²₁) tests whether the violation rate equals
the nominal level. *Christoffersen* adds an independence test (first-order Markov
on the hit sequence, LR ~ χ²₁) and a joint conditional-coverage test (LR ~ χ²₂)
— this is what catches violations that *cluster* in crises even when the total
count looks right. Both baselines (historical simulation, EWMA) are scored on
the identical out-of-sample window for a fair comparison.

### Robustness & numerical care

The estimator is built to fail loudly rather than silently:

- **Robust standard errors** (Bollerslev-Wooldridge sandwich) by default, valid
  under distributional misspecification; `cov_type="hessian"` for the naive
  inverse observed information.
- **Conditioning guard** — SEs from an ill-conditioned Hessian (`cond > 1e12`)
  are voided with a warning instead of returned as plausible-looking garbage.
- **Boundary detection** — a parameter pinned on a constraint (`alpha → 0`,
  persistence `→ 1`, `|beta| → 1`, `ν → 2`, `|λ| → 1`) has its SE set to NaN with
  a warning, since the asymptotic-normal SE is invalid there.
- **Convergence by gradient** — convergence is judged from the gradient at the
  optimum, not just the optimizer flag (L-BFGS-B reports spurious failures at
  flat optima); genuine non-convergence is warned, and the rolling backtest
  counts failed re-estimations.
- **Warm-start safety** — the inverse parameter transform clamps so a
  boundary fit can never produce a non-finite warm start for the next refit.
- **Finite penalties** — invalid parameter regions return a large finite NLL so
  the optimizer steps away cleanly rather than crashing on a NaN; the EGARCH
  recursion uses `error_model="numpy"` so log-variance underflow yields `inf`,
  not a `ZeroDivisionError`.

## Development

```bash
pip install -e ".[dev]"
pytest -q                       # includes the arch oracle validation tests
ruff check src tests examples
```

The `arch` library is a **test-only** dependency: it is used as an oracle in
`tests/test_against_arch.py` and is never imported by `src/volkit/`.

See `SCOPE.md` for design notes: the math each component encodes, the design
decisions behind it, and the build order I followed.
