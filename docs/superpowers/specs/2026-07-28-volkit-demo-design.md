# volkit demo frontend — design

Approved direction (user pre-approved the F1 pattern: polished hybrid
showcase + interactive centerpiece, no review loop). Purpose: Vercel-deployable
live demo linked from the Finance resume.

## Direction

"A working paper that computes." Cool paper-white surfaces, statistical-table
typography (Newsreader display serif, Source Sans 3 body, IBM Plex Mono data),
single oxblood accent. Explicitly NOT the F1 timing-screen look and NOT the
warm-cream/terracotta default. Signature element: the VaR exception timeline —
crisis-shaded volatility/VaR chart with violation tick marks and live
PASS/FAIL verdict chips.

Palette (validated, light surface #FFFFFF): series oxblood #8C2F39
(GARCH-skewt), blue #2A5DB0 (GARCH-t), amber #B87A00 (EWMA), violet #5E48B5
(historical sim). Identity always carried by direct labels/legend too.

## Data

`demo_export.json` produced by running the actual library
(scripts/export_volkit.py): 5,000+ ^GSPC returns with dates, rolling
out-of-sample VaR series for 4 models × {5%, 1%}, Kupiec/Christoffersen stats,
and full-sample GARCH-t / GJR-t / EGARCH-t fits (params, AIC/BIC, persistence,
half-life, conditional vol).

## Page structure

1. **Masthead/hero** — journal-style title block, abstract paragraph, stat
   strip (4,000+ OOS days · 3 models × 3 innovations · ≤1e-3 vs arch oracle ·
   2 coverage tests).
2. **From scratch, against an oracle** — architecture cards: Numba recursions,
   MLE via unconstrained reparameterization + robust SEs, Hansen skewed-t,
   `arch` used only as a test oracle.
3. **Backtest explorer (centerpiece)** — model picker × VaR level toggle;
   exception timeline (returns, VaR line, violation ticks, 2008/2020 shading);
   verdict panel where violations, Kupiec and Christoffersen statistics are
   RECOMPUTED IN THE BROWSER from the embedded series (TS port in
   `lib/risk.ts`, unit-tested against the Python-exported stats); full 4×2
   comparison table.
4. **Volatility lab** — conditional-vol chart for the three full-sample fits +
   parameter table (ω, α, β, γ, ν, persistence, half-life, AIC).
5. **Methodology notes + footer** (repo, portfolio links).

## Verification

Vitest: chi-square CDF, Kupiec/Christoffersen match Python to 1e-2 in p,
violation counts exact. `next build` gate. Playwright(Firefox) visual +
interaction loop (toggle model/alpha → verdicts and chart update; mobile
overflow check).
