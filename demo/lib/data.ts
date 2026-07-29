// Typed access to demo_export.json — real outputs from running the volkit
// library (see ../scripts/export_volkit.py in the repo root): rolling
// out-of-sample VaR forecasts, coverage-test statistics, and full-sample fits.

import raw from "./volkit-export.json";

export type ModelKey = "GARCH-skewt" | "GARCH-t" | "EWMA (RiskMetrics)" | "Historical sim";
export type Alpha = 0.05 | 0.01;

export interface BacktestExport {
  var: number[];
  nViol: number;
  expected: number;
  nObs: number;
  kupiecStat: number;
  kupiecP: number;
  christStat: number;
  christP: number;
}

export interface FitExport {
  params: Record<string, number>;
  aic: number;
  bic: number;
  loglik: number;
  persistence: number;
  halflife: number;
  condVol: number[];
}

interface Export {
  ticker: string;
  window: number;
  refitEvery: number;
  dates: string[];
  returns: number[];
  backtests: Record<string, BacktestExport>;
  fits: Record<string, FitExport>;
}

const data = raw as unknown as Export;

export const TICKER = data.ticker;
export const WINDOW = data.window;
export const REFIT_EVERY = data.refitEvery;
export const DATES = data.dates;
export const RETURNS = data.returns;
export const OOS_DATES = data.dates.slice(data.window);
export const OOS_RETURNS = data.returns.slice(data.window);
export const FITS = data.fits;

export const MODELS: { key: ModelKey; short: string; cssVar: string; kind: string }[] = [
  { key: "GARCH-skewt", short: "GARCH skew-t", cssVar: "var(--series-skewt)", kind: "volkit MLE" },
  { key: "GARCH-t", short: "GARCH t", cssVar: "var(--series-t)", kind: "volkit MLE" },
  { key: "EWMA (RiskMetrics)", short: "EWMA", cssVar: "var(--series-ewma)", kind: "baseline" },
  { key: "Historical sim", short: "Hist. sim", cssVar: "var(--series-hist)", kind: "baseline" },
];

export function getBacktest(model: ModelKey, alpha: Alpha): BacktestExport {
  return data.backtests[`${model}|${alpha}`];
}

/** Crisis windows shaded in the charts. */
export const CRISES = [
  { label: "GFC", from: "2008-09-01", to: "2009-06-30" },
  { label: "COVID", from: "2020-02-15", to: "2020-04-30" },
];
