// TypeScript port of volkit's coverage backtests (src/volkit/risk/backtests.py).
// Recomputed live in the browser from the embedded VaR series; unit-tested
// against the Python-exported statistics in risk.test.ts.

/** Regularized lower incomplete gamma P(a, x) via series/continued fraction. */
function gammainc(a: number, x: number): number {
  if (x <= 0) return 0;
  const gln = lgamma(a);
  if (x < a + 1) {
    // series expansion
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let i = 0; i < 200; i++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 1e-14) break;
    }
    return sum * Math.exp(-x + a * Math.log(x) - gln);
  }
  // continued fraction for Q, return 1 - Q
  let b = x + 1 - a;
  let c = 1 / 1e-300;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i < 200; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (Math.abs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 1e-14) break;
  }
  return 1 - Math.exp(-x + a * Math.log(x) - gln) * h;
}

/** Lanczos log-gamma. */
function lgamma(z: number): number {
  const g = [
    676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012,
    9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - lgamma(1 - z);
  }
  z -= 1;
  let x = 0.99999999999980993;
  for (let i = 0; i < g.length; i++) x += g[i] / (z + i + 1);
  const t = z + g.length - 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

/** Survival function of chi-square with k degrees of freedom. */
export function chi2Sf(x: number, k: number): number {
  if (x <= 0) return 1;
  return Math.max(0, Math.min(1, 1 - gammainc(k / 2, x / 2)));
}

/** hits[i] = 1 when realized loss exceeded VaR: loss -r > VaR ⇔ r < -VaR. */
export function computeHits(returns: number[], varSeries: number[]): number[] {
  return returns.map((r, i) => (r < -varSeries[i] ? 1 : 0));
}

export interface CoverageTest {
  stat: number;
  pValue: number;
  pass: boolean;
}

/** Kupiec proportion-of-failures LR test (unconditional coverage). */
export function kupiec(hits: number[], alpha: number): CoverageTest {
  const n = hits.length;
  const x = hits.reduce((s, h) => s + h, 0);
  const pihat = x / n;
  let stat: number;
  if (x === 0) {
    stat = -2 * n * Math.log(1 - alpha);
  } else if (x === n) {
    stat = -2 * n * Math.log(alpha);
  } else {
    stat =
      -2 *
      ((n - x) * Math.log((1 - alpha) / (1 - pihat)) +
        x * Math.log(alpha / pihat));
  }
  const pValue = chi2Sf(stat, 1);
  return { stat, pValue, pass: pValue > 0.05 };
}

/** Christoffersen conditional coverage LR test (independence + coverage). */
export function christoffersen(hits: number[], alpha: number): CoverageTest {
  let n00 = 0, n01 = 0, n10 = 0, n11 = 0;
  for (let i = 1; i < hits.length; i++) {
    if (hits[i - 1] === 0 && hits[i] === 0) n00++;
    else if (hits[i - 1] === 0 && hits[i] === 1) n01++;
    else if (hits[i - 1] === 1 && hits[i] === 0) n10++;
    else n11++;
  }
  const pi01 = n01 / Math.max(n00 + n01, 1);
  const pi11 = n11 / Math.max(n10 + n11, 1);
  const pi = (n01 + n11) / Math.max(n00 + n01 + n10 + n11, 1);

  const ln = (v: number) => (v > 0 ? Math.log(v) : 0);
  const logL1 =
    n00 * ln(1 - pi01) + n01 * ln(pi01) + n10 * ln(1 - pi11) + n11 * ln(pi11);
  const logL0 = (n00 + n10) * ln(1 - pi) + (n01 + n11) * ln(pi);
  const lrInd = -2 * (logL0 - logL1);

  const lrUc = kupiec(hits, alpha).stat;
  const stat = lrUc + lrInd;
  const pValue = chi2Sf(stat, 2);
  return { stat, pValue, pass: pValue > 0.05 };
}

export interface BacktestVerdict {
  nObs: number;
  nViolations: number;
  expected: number;
  rate: number;
  kupiec: CoverageTest;
  christoffersen: CoverageTest;
  pass: boolean;
}

export function backtest(returns: number[], varSeries: number[], alpha: number): BacktestVerdict {
  const hits = computeHits(returns, varSeries);
  const nViolations = hits.reduce((s, h) => s + h, 0);
  const k = kupiec(hits, alpha);
  const c = christoffersen(hits, alpha);
  return {
    nObs: hits.length,
    nViolations,
    expected: alpha * hits.length,
    rate: nViolations / hits.length,
    kupiec: k,
    christoffersen: c,
    pass: k.pass && c.pass,
  };
}
