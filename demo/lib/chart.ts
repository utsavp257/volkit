// Small shared helpers for the SVG charts.

/** Decimate a series to ≤ maxPoints while preserving spikes: keep the min and
 *  max sample of each bucket, in x order. Returns [index, value] pairs. */
export function decimateMinMax(values: number[], maxPoints = 1200): [number, number][] {
  const n = values.length;
  if (n <= maxPoints) return values.map((v, i) => [i, v]);
  const bucket = Math.ceil(n / (maxPoints / 2));
  const out: [number, number][] = [];
  for (let start = 0; start < n; start += bucket) {
    const end = Math.min(start + bucket, n);
    let iMin = start, iMax = start;
    for (let i = start + 1; i < end; i++) {
      if (values[i] < values[iMin]) iMin = i;
      if (values[i] > values[iMax]) iMax = i;
    }
    const [a, b] = iMin <= iMax ? [iMin, iMax] : [iMax, iMin];
    out.push([a, values[a]]);
    if (b !== a) out.push([b, values[b]]);
  }
  return out;
}

export function pathFrom(points: [number, number][], x: (i: number) => number, y: (v: number) => number): string {
  return points
    .map(([i, v], k) => `${k === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`)
    .join("");
}

/** First index in `dates` (ISO strings, ascending) at or after `iso`. */
export function dateIndex(dates: string[], iso: string): number {
  let lo = 0, hi = dates.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (dates[mid] < iso) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Sparse year tick indices for a date axis. */
export function yearTicks(dates: string[], every = 2): { i: number; label: string }[] {
  const ticks: { i: number; label: string }[] = [];
  let lastYear = "";
  dates.forEach((d, i) => {
    const y = d.slice(0, 4);
    if (y !== lastYear) {
      lastYear = y;
      if (Number(y) % every === 0) ticks.push({ i, label: y });
    }
  });
  return ticks;
}
