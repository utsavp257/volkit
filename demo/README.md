# volkit — live demo

Demo frontend for [`volkit`](https://github.com/utsavp257/volkit). Presents the
library's real outputs — rolling out-of-sample VaR forecasts, coverage-test
statistics, full-sample GARCH/GJR/EGARCH fits on the S&P 500 — and recomputes
the Kupiec and Christoffersen tests **live in the browser** from the embedded
forecast series. The TypeScript port of the tests (`lib/risk.ts`) is unit-tested
to reproduce the Python library's statistics to 1e-3.

## Stack

Next.js 16 (App Router) · React 19 · TypeScript · Tailwind v4 · hand-rolled SVG
charts · no backend, fully static.

Next.js 16 changed enough APIs and conventions that older tutorials and Stack
Overflow answers are frequently wrong for it. The version-matched guides ship
inside the package at `node_modules/next/dist/docs/` — check those before
following anything found elsewhere, and take deprecation warnings at face value.

## Develop

```bash
npm install
npm run dev        # http://localhost:3000
npx vitest run     # coverage-test port vs Python reference
npm run build
```

## Deploy to Vercel

1. Push the volkit repo to GitHub.
2. Vercel → **Add New Project** → import `volkit`.
3. Set **Root Directory** to `demo/`.
4. Deploy — no environment variables needed.

## Data provenance

`lib/volkit-export.json` is produced by running the actual library
(rolling backtests: 1,500-day window, refit every 10 days, ^GSPC from
2004; full-sample fits with Student-t innovations). Regenerate with the
export scripts described in the repo README, then copy over this file.

`scripts/review.mjs` is the Playwright (Firefox) self-review harness used
during development.
