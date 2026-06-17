# volkit — Project Scope & Build Spec

A from-scratch GARCH-family volatility estimation library and a GARCH-based
Value-at-Risk / Expected-Shortfall backtesting engine, written in Python.

This document is the contract for the implementing agent. It defines what to
build, the math to implement, the acceptance criteria, and the build order.
Read this fully before writing code. The repo skeleton (stub files with
signatures and TODOs) accompanies this document.

---

## 0. Purpose and positioning

This is a portfolio project targeting Python quant-developer roles. The thing
being demonstrated is **not** "I know what GARCH is" — it is:

1. Correct implementation of maximum-likelihood estimation under constraints,
   written by hand rather than delegated to a library.
2. Numerical/performance engineering (Numba-accelerated recursions, sane
   optimization).
3. Honest out-of-sample model validation (this is the part most candidates
   get wrong, and the part that most distinguishes the project).
4. Production-flavored software: clean API, tests, CI, docs, reproducibility.

**Hard rule for the implementer:** the `arch` library may be used ONLY in the
test suite as an oracle to validate our estimates against. It must never be
imported by `src/volkit/` code. The whole point is that we wrote the estimator.

---

## 1. Phase 1 — GARCH estimation library

### 1.1 Models to support

| Model            | Variance equation | Captures |
|------------------|-------------------|----------|
| GARCH(1,1)       | baseline          | volatility clustering |
| GJR-GARCH(1,1,1) | leverage term     | asymmetry (bad news ↑ vol more) |
| EGARCH(1,1)      | log-variance      | asymmetry, no positivity constraints |
| GARCH(p,q)       | general lag orders | (stretch goal) |

### 1.2 Innovation distributions

- Normal (Gaussian) — baseline.
- Student's t (standardized, ν > 2) — fat tails, essential for finance.
- Skewed Student's t (Hansen 1994) — stretch goal.

### 1.3 The math the implementer must encode

Notation: returns `r_t`, mean `μ`, innovation `ε_t = r_t − μ`,
conditional variance `σ²_t`, standardized residual `z_t = ε_t / σ_t`.

**GARCH(1,1):**
```
ε_t = σ_t z_t,    z_t ~ iid (0, 1)
σ²_t = ω + α ε²_{t-1} + β σ²_{t-1}
constraints: ω > 0, α ≥ 0, β ≥ 0, α + β < 1   (covariance stationarity)
unconditional variance = ω / (1 − α − β)
```

**GJR-GARCH(1,1,1):**
```
σ²_t = ω + (α + γ·1[ε_{t-1} < 0]) ε²_{t-1} + β σ²_{t-1}
stationarity (symmetric innovations): α + β + γ/2 < 1
```

**EGARCH(1,1):**
```
ln σ²_t = ω + α(|z_{t-1}| − E|z_{t-1}|) + γ z_{t-1} + β ln σ²_{t-1}
for Gaussian z: E|z| = sqrt(2/π)
stationarity: |β| < 1     (no positivity constraints — that is the point of EGARCH)
```

**Gaussian log-likelihood:**
```
ℓ = −½ Σ_t [ ln(2π) + ln σ²_t + ε²_t / σ²_t ]
```

**Standardized Student-t log-likelihood (ν > 2, scaled so Var = 1):**
```
ℓ_t = ln Γ((ν+1)/2) − ln Γ(ν/2) − ½ ln(π(ν−2))
      − ½ ln σ²_t − ((ν+1)/2) ln(1 + ε²_t / (σ²_t (ν−2)))
ℓ   = Σ_t ℓ_t
```

We **maximize** ℓ, i.e. minimize `−ℓ`.

### 1.4 Constrained optimization

`scipy.optimize.minimize` is unconstrained-friendly with L-BFGS-B (box bounds)
or supports nonlinear constraints with SLSQP/trust-constr. Two acceptable
approaches — pick one and document it:

- **Reparameterization** (preferred): optimize transformed unconstrained
  parameters and map back, e.g. softplus for positivity (ω = log(1+e^θ)),
  logistic mapping for the (α, β) simplex so α + β < 1. Cleaner gradients,
  no constraint machinery.
- **Constrained SLSQP**: pass explicit inequality constraints. Simpler to read,
  occasionally less stable.

Variance recursion initialization: seed `σ²_0` with the sample variance of the
returns (a standard, defensible choice). Document the choice.

### 1.5 Parameter standard errors

Compute the covariance of the estimates via one of:
- Inverse of the numerical Hessian of the negative log-likelihood at the
  optimum (use `numdifftools` or a finite-difference Hessian), or
- The OPG / BHHH estimator (outer product of per-observation score vectors).

Report standard errors, t-stats, and p-values in the results object.

### 1.6 Forecasting

- Multi-step-ahead conditional variance forecasts. For GARCH(1,1) the analytic
  h-step forecast converges to the unconditional variance; implement it
  analytically where closed form exists, and by simulation for EGARCH.
- One-step-ahead variance is the workhorse for Phase 2.

### 1.7 Diagnostics & model selection

- AIC and BIC.
- Ljung–Box test on standardized residuals and on squared standardized
  residuals (the latter should show no remaining ARCH effects if the model fits).
- Persistence (α + β), half-life of a shock.

### 1.8 Phase 1 acceptance criteria

1. On simulated data with known parameters, the estimator recovers them within
   tolerance (a "recovery test" — simulate from known ω, α, β, then estimate).
2. On real S&P 500 daily returns, our GARCH(1,1), GJR, and EGARCH parameter
   estimates match `arch` to a documented tolerance (e.g. params within 1e-3,
   log-likelihood within 1e-2). This lives in `tests/test_against_arch.py`.
3. `pytest` is green; CI runs it on push.
4. `README.md` shows a reproducible figure (conditional vol over a crisis
   period, e.g. 2008 or 2020) generated by `examples/fit_sp500.py`.
5. The CLI runs end-to-end: `volkit fit --ticker SPY --model gjr --dist t`.

---

## 2. Phase 2 — VaR / Expected-Shortfall backtesting engine

Built on Phase 1's one-step-ahead volatility forecasts. This is the part that
signals risk maturity.

### 2.1 Risk measures

For a one-day horizon, with conditional mean `μ` and conditional sigma `σ_t`,
and `q_α` = the α-quantile of the standardized innovation distribution
(a negative number for small α):

```
VaR_α(t)  = −(μ + σ_t · q_α)            # reported as a positive loss
```

**Expected Shortfall**, closed forms:
```
Normal:   ES_α = −μ + σ_t · φ(Φ⁻¹(α)) / α
Student-t: closed form in terms of the t density at its α-quantile (implement
           the standardized-t version; cite the formula in the docstring)
```

### 2.2 Rolling out-of-sample protocol (the production-flavored core)

- Expanding or rolling window. At each step t: estimate the model on data up to
  t, produce the one-step-ahead VaR/ES for t+1, record whether t+1's realized
  return breaches it (a "violation" / "hit"), roll forward.
- Re-estimation can be every day (expensive) or every k days (document k).
- This loop is the expensive part — make it the place where performance work
  shows (warm-starting the optimizer from the previous fit is a nice touch).

### 2.3 Backtests

- **Kupiec (1995) unconditional coverage (POF), LR ~ χ²(1):**
  tests whether the violation rate equals the nominal level p.
  ```
  LR_uc = −2 ln[ (1−p)^(N−x) p^x  /  ((1−x/N)^(N−x) (x/N)^x ) ]
  ```
  where N = observations, x = violations.
- **Christoffersen (1998) conditional coverage, LR ~ χ²(2):**
  `LR_cc = LR_uc + LR_ind`, where `LR_ind` tests independence of violations via
  a first-order Markov chain on the hit sequence (violations should not cluster).
- Stretch: Engle–Manganelli Dynamic Quantile test; Acerbi–Székely ES backtest.

### 2.4 Benchmarks (to show the GARCH model adds value)

Implement two cheap baselines and compare violation behavior against them:
- Historical simulation VaR (empirical quantile of a trailing window).
- RiskMetrics / EWMA variance (λ ≈ 0.94), then VaR off that.

A good result table shows GARCH-t passing both backtests at 1% and 5% while one
or both baselines fail somewhere — that is the punchline of the project.

### 2.5 Phase 2 acceptance criteria

1. Rolling backtest runs over ≥ 10 years of daily data and produces an exception
   report (violation counts, expected counts, Kupiec & Christoffersen p-values).
2. Backtest statistics validated against a hand-computed small example in
   `tests/test_backtests.py`.
3. An exceptions plot (returns with VaR line and breaches marked), generated by
   `examples/var_backtest.py`.
4. README documents the comparison table across GARCH-t / historical / EWMA.

---

## 3. Data

- Daily prices: `yfinance` or `pandas-datareader` (Stooq) — index like `^GSPC`
  (S&P 500) or `SPY`, 20+ years.
- Returns: log returns `r_t = ln(P_t / P_{t-1})`, scaled to percent (×100) — a
  common convention that keeps the optimizer well-conditioned. Document the
  scaling because it changes the magnitude of ω.
- Handle missing days, splits/dividends (use adjusted close), and de-mean
  decisions explicitly.

---

## 4. Engineering standards

- Python ≥ 3.10, `src/` layout, `pyproject.toml` (hatchling or setuptools).
- Type hints throughout; `numpy`, `scipy`, `pandas`, `numba` as core deps.
- `numba` (`@njit`) for the variance recursions; everything else vectorized.
- Tests with `pytest`; CI via GitHub Actions on push/PR.
- Lint/format: `ruff` + `black`. Optional `mypy`.
- Docstrings (NumPy style) on every public function, with the math.
- A `README.md` that a recruiter can skim in 60 seconds: what it is, a result
  figure, the headline backtest table, how to reproduce.

---

## 5. Suggested build order (milestones)

1. **M1 — Data + recursions.** `data.py` (fetch, log returns) and
   `recursions.py` (Numba GARCH variance recursion). Unit-test the recursion
   against a hand-rolled Python loop.
2. **M2 — Gaussian GARCH(1,1) MLE.** `distributions.py` (normal loglik),
   `estimation.py` (optimizer + reparmeterization), `results.py`. Recovery test
   on simulated data.
3. **M3 — Validate vs `arch`.** Wire `tests/test_against_arch.py`. This is the
   credibility gate — do not move on until it passes.
4. **M4 — Student-t + GJR + EGARCH.** Add distributions and model variants.
5. **M5 — Std errors, forecasting, diagnostics, CLI, example figure.** Phase 1
   complete and presentable here.
6. **M6 — Risk measures.** `risk/var.py`, `risk/es.py`.
7. **M7 — Rolling backtest loop + Kupiec/Christoffersen.** `risk/backtests.py`.
8. **M8 — Benchmarks + comparison table + exceptions plot.** Phase 2 complete.

A reasonable scope cut if time is tight: ship M1–M5 (Phase 1) as v0.1, then
M6–M8 (Phase 2) as v0.2. Each is independently resume-worthy; together they are
strong.

---

## 6. Reference papers (for docstrings / README citations)

- Engle (1982), *Autoregressive Conditional Heteroscedasticity...*, Econometrica.
- Bollerslev (1986), *Generalized ARCH*, J. Econometrics.
- Nelson (1991), *Conditional Heteroskedasticity in Asset Returns* (EGARCH).
- Glosten, Jagannathan, Runkle (1993) (GJR-GARCH).
- Hansen (1994), *Autoregressive Conditional Density Estimation* (skewed-t).
- Kupiec (1995), *Techniques for Verifying the Accuracy of Risk Measurement Models*.
- Christoffersen (1998), *Evaluating Interval Forecasts*, Int. Economic Review.

(These are classic, settled references; the implementer should still confirm
exact titles/years when writing the bibliography.)
