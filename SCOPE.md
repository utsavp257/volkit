# volkit — design notes & build plan

A from-scratch GARCH-family volatility estimation library and a GARCH-based
Value-at-Risk / Expected-Shortfall backtesting engine, written in Python.

These are my working notes for the project: what it is meant to demonstrate, the
math each component encodes, the design decisions I made and why, the criteria I
held each phase to, and the order I built it in. Status markers note where the
final code diverged from the original plan.

---

## 0. Purpose and positioning

This is a portfolio project targeting Python quant-developer roles. The thing I
want it to demonstrate is **not** "I know what GARCH is" — it is:

1. Correct implementation of maximum-likelihood estimation under constraints,
   written by hand rather than delegated to a library.
2. Numerical/performance engineering (Numba-accelerated recursions, sane
   optimization).
3. Honest out-of-sample model validation — the part most portfolio projects skip,
   and the part that most distinguishes this one.
4. Production-flavored software: clean API, tests, CI, docs, reproducibility.

**Hard rule:** the `arch` library may be used ONLY in the test suite, as an
oracle to validate my estimates against. It must never be imported by
`src/volkit/`. The whole point is that I wrote the estimator.

---

## 1. Phase 1 — GARCH estimation library

### 1.1 Models

| Model            | Variance equation | Captures | Status |
|------------------|-------------------|----------|--------|
| GARCH(1,1)       | baseline          | volatility clustering | shipped |
| GJR-GARCH(1,1,1) | leverage term     | asymmetry (bad news ↑ vol more) | shipped |
| EGARCH(1,1)      | log-variance      | asymmetry, no positivity constraints | shipped |
| GARCH(p,q)       | general lag orders | longer memory | not implemented — `GARCH(p, q)` raises for `(p, q) != (1, 1)` |

### 1.2 Innovation distributions

- Normal (Gaussian) — baseline. *Shipped.*
- Student's t (standardized, ν > 2) — fat tails, essential for finance. *Shipped.*
- Skewed Student's t (Hansen 1994) — originally a stretch goal. *Shipped, and it
  turned out to be necessary:* symmetric-t under-covers the left tail on equity
  returns, so this is what carries the headline backtest result.

### 1.3 The math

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

`scipy.optimize.minimize` is unconstrained-friendly with L-BFGS-B (box bounds) or
supports nonlinear constraints with SLSQP/trust-constr. The two viable routes
were explicit constraints via SLSQP, or reparameterization.

**Decision: reparameterization**, with L-BFGS-B on the transformed parameters.
Optimize unconstrained values and map them back so the constraints hold by
construction — softplus for positivity (`ω = log(1+e^θ)`), a persistence ×
simplex-split map so `α + β < 1`, a 3-way softmax for GJR so
`α + β + γ/2 < 1`, tanh for `|β| < 1`. Cleaner gradients, no constraint
machinery, and no risk of the optimizer wandering into an invalid region and
returning NaN. Implemented in `estimation.py`; the full transform table is in
that module's docstring.

**Variance recursion initialization.** The plan was to seed `σ²_0` with the
sample variance of the returns — a standard, defensible choice. **Changed during
M3:** the final code uses a RiskMetrics-style EWMA of the early squared residuals
(λ = 0.94 over the first 75 observations). Both are defensible seeds for the
unobserved pre-sample variance, but the EWMA weighting is what `arch` does, and
matching it removed an otherwise O(1) level offset in the log-likelihood that was
blocking the oracle test. See `estimation.backcast`.

### 1.5 Parameter standard errors

Covariance of the estimates from the numerical Hessian of the negative
log-likelihood at the optimum (`numdifftools`), pushed through the parameter
transform with the delta method so the reported SEs live in the natural
(constrained) space.

**Default is the robust Bollerslev-Wooldridge sandwich** `H⁻¹ (G'G) H⁻¹`, where
`G` is the matrix of per-observation score vectors — valid under distributional
misspecification, and what `arch` reports by default. `cov_type="hessian"` gives
the naive inverse observed information `H⁻¹`. Report standard errors, t-stats,
and p-values in the results object.

Guards worth having (added late, see §7): void the SEs when the Hessian is
ill-conditioned or a parameter sits on a constraint boundary, rather than
returning plausible-looking garbage.

### 1.6 Forecasting

- Multi-step-ahead conditional variance forecasts. For GARCH(1,1) the analytic
  h-step forecast converges to the unconditional variance; implement it
  analytically where a closed form exists, and by simulation for EGARCH (whose
  variance *level* has no closed form, being the exponential of an ARMA-like
  log-variance process).
- One-step-ahead variance is the workhorse for Phase 2.

### 1.7 Diagnostics & model selection

- AIC and BIC.
- Ljung–Box test on standardized residuals and on squared standardized
  residuals (the latter should show no remaining ARCH effects if the model fits).
- Persistence (α + β), half-life of a shock.

### 1.8 Phase 1 acceptance criteria

1. On simulated data with known parameters, the estimator recovers them within
   tolerance (a "recovery test" — simulate from known ω, α, β, then estimate).
2. On simulated GARCH/GJR/EGARCH data, my parameter estimates match `arch` to a
   documented tolerance (params within 1e-3, log-likelihood within 5e-2). This
   lives in `tests/test_against_arch.py`.
3. `pytest` is green; CI runs it on push.
4. `README.md` shows a reproducible figure (conditional vol over a crisis
   period, e.g. 2008 or 2020) generated by `examples/fit_sp500.py`.
5. The CLI runs end-to-end: `volkit fit --ticker SPY --model gjr --dist t`.

All five met.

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

**Expected Shortfall** — the mean loss conditional on breaching VaR:
```
Normal:    ES_α = −μ + σ_t · φ(Φ⁻¹(α)) / α
Student-t: closed form in terms of the t density at its α-quantile, in the
           standardized (unit-variance) parameterization; formula cited in the
           docstring of `risk/es.py`
Skewed-t:  no compact closed form — integrate the quantile function over the
           tail numerically
```

### 2.2 Rolling out-of-sample protocol (the core of this phase)

- Rolling or expanding window. At each step t: estimate on data up to t, produce
  the one-step-ahead VaR/ES for t+1, record whether t+1's realized return
  breaches it (a "violation" / "hit"), roll forward.
- Re-estimation every k days rather than daily, since daily is expensive and
  rarely moves the forecast materially. **k = 10**, window = 1,500 days.
- This loop is the expensive part, so it is where the performance work shows:
  the optimizer is **warm-started** from the previous fit, and the
  standard-error Hessian is skipped during refits.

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
- Not implemented: Engle–Manganelli Dynamic Quantile test, Acerbi–Székely ES
  backtest. Both are natural next additions.

### 2.4 Benchmarks (to show the GARCH model adds value)

Two cheap baselines, scored on the identical out-of-sample window:
- Historical simulation VaR (empirical quantile of a trailing window).
- RiskMetrics / EWMA variance (λ ≈ 0.94), then Gaussian VaR off that.

The result I was hoping for: a GARCH model passing both backtests at 1% and 5%
while one or both baselines fail somewhere. That is the punchline of the project.

**Outcome:** GARCH-skewt passes both at both levels; GARCH-t, EWMA, and
historical simulation each fail somewhere. Historical simulation is the
instructive one — it nails the violation *count* at 1% yet fails Christoffersen
at p ≈ 0.000, because it reacts too slowly and its breaches cluster in crises.

### 2.5 Phase 2 acceptance criteria

1. Rolling backtest runs over ≥ 10 years of daily data and produces an exception
   report (violation counts, expected counts, Kupiec & Christoffersen p-values).
2. Backtest statistics validated against a hand-computed small example in
   `tests/test_backtests.py`.
3. An exceptions plot (returns with VaR line and breaches marked) from
   `examples/var_backtest.py`.
4. README documents the comparison table across GARCH / historical / EWMA.

All four met, over 4,149 out-of-sample days.

---

## 3. Data

- Daily prices: `yfinance` with a `pandas-datareader` (Stooq) fallback — index
  like `^GSPC` (S&P 500) or `SPY`, 20+ years. Cached on disk under `data_cache/`.
- Returns: log returns `r_t = ln(P_t / P_{t-1})`, scaled to percent (×100) — a
  common convention that keeps the optimizer well-conditioned. The scaling is
  documented because it changes the magnitude of ω (by 100²).
- Adjusted close, so splits/dividends are handled by the source. De-meaning is
  off by default: the models carry the mean themselves.

---

## 4. Engineering standards

- Python ≥ 3.10, `src/` layout, `pyproject.toml` (hatchling).
- Type hints throughout; `numpy`, `scipy`, `pandas`, `numba` as core deps.
- `numba` (`@njit`) for the variance recursions; everything else vectorized.
- Tests with `pytest`; CI via GitHub Actions on push/PR.
- Lint/format: `ruff` + `black`.
- Docstrings (NumPy style) on every public function, with the math.
- A `README.md` that a recruiter can skim in 60 seconds: what it is, a result
  figure, the headline backtest table, how to reproduce.

---

## 5. Build order

1. **M1 — Data + recursions.** `data.py` (fetch, log returns) and
   `recursions.py` (Numba GARCH variance recursion). Unit-test the recursion
   against a hand-rolled Python loop.
2. **M2 — Gaussian GARCH(1,1) MLE.** `distributions.py` (normal loglik),
   `estimation.py` (optimizer + reparameterization), `results.py`. Recovery test
   on simulated data.
3. **M3 — Validate vs `arch`.** Wire `tests/test_against_arch.py`. This is the
   credibility gate — do not move on until it passes.
4. **M4 — Student-t + GJR + EGARCH.** Add distributions and model variants.
5. **M5 — Std errors, forecasting, diagnostics, CLI, example figure.** Phase 1
   complete and presentable here.
6. **M6 — Risk measures.** `risk/var.py`, `risk/es.py`.
7. **M7 — Rolling backtest loop + Kupiec/Christoffersen.** `risk/backtests.py`.
8. **M8 — Benchmarks + comparison table + exceptions plot.** Phase 2 complete.

Fallback if I ran short on time: ship M1–M5 (Phase 1) as v0.1, then M6–M8
(Phase 2) as v0.2 — each is independently resume-worthy, together they are
stronger. Not needed; both phases landed.

---

## 6. Reference papers

- Engle (1982), *Autoregressive Conditional Heteroscedasticity...*, Econometrica.
- Bollerslev (1986), *Generalized ARCH*, J. Econometrics.
- Nelson (1991), *Conditional Heteroskedasticity in Asset Returns* (EGARCH).
- Glosten, Jagannathan, Runkle (1993) (GJR-GARCH).
- Hansen (1994), *Autoregressive Conditional Density Estimation* (skewed-t).
- Jondeau & Rockinger (2003) — the skewed-t quantile form used in `distributions.py`.
- Kupiec (1995), *Techniques for Verifying the Accuracy of Risk Measurement Models*.
- Christoffersen (1998), *Evaluating Interval Forecasts*, Int. Economic Review.
- Bollerslev & Wooldridge (1992) — the robust QMLE sandwich covariance.

---

## 7. Post-M8 hardening

Work done after the two phases landed, driven by making the estimator fail loudly
rather than silently:

- Robust (Bollerslev-Wooldridge) standard errors as the default, `cov_type`
  switch for the naive Hessian version, both via the delta method.
- Hessian conditioning guard (`cond > 1e12` → NaN SEs + warning).
- Constraint-boundary detection (`α → 0`, persistence `→ 1`, `|β| → 1`, `ν → 2`,
  `|λ| → 1`) → NaN SEs + warning, since asymptotic normality fails there.
- Convergence judged by the gradient at the optimum, not just the L-BFGS-B
  success flag, which reports spurious failures at flat optima.
- Warm-start safety: the inverse transform clamps so a boundary fit can never
  produce a non-finite warm start for the next refit.
- The rolling backtest counts non-converged re-estimations and surfaces them on
  the report.
