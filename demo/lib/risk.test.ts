import { describe, it, expect } from "vitest";
import { backtest, chi2Sf, computeHits } from "./risk";
import { getBacktest, MODELS, OOS_RETURNS } from "./data";

describe("chi2Sf", () => {
  it("matches known chi-square survival values", () => {
    expect(chi2Sf(3.841, 1)).toBeCloseTo(0.05, 3);
    expect(chi2Sf(5.991, 2)).toBeCloseTo(0.05, 3);
    expect(chi2Sf(0, 1)).toBe(1);
  });
});

describe("browser backtests reproduce the Python library", () => {
  for (const model of MODELS) {
    for (const alpha of [0.05, 0.01] as const) {
      it(`${model.key} @ ${alpha}`, () => {
        const ref = getBacktest(model.key, alpha);
        const v = backtest(OOS_RETURNS, ref.var, alpha);
        expect(v.nObs).toBe(ref.nObs);
        expect(v.nViolations).toBe(ref.nViol);
        expect(v.kupiec.stat).toBeCloseTo(ref.kupiecStat, 2);
        expect(v.kupiec.pValue).toBeCloseTo(ref.kupiecP, 3);
        expect(v.christoffersen.stat).toBeCloseTo(ref.christStat, 2);
        expect(v.christoffersen.pValue).toBeCloseTo(ref.christP, 3);
      });
    }
  }
});

describe("computeHits", () => {
  it("flags exactly the days the loss exceeds VaR", () => {
    expect(computeHits([-2.0, -0.5, 1.0], [1.5, 1.5, 1.5])).toEqual([1, 0, 0]);
  });
});
