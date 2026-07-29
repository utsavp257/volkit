"use client";

import { useMemo, useState } from "react";
import { CRISES, DATES, FITS, TICKER } from "@/lib/data";
import { dateIndex, decimateMinMax, pathFrom, yearTicks } from "@/lib/chart";

const FIT_KEYS = Object.keys(FITS);
const W = 880;
const H = 300;
const PAD = { top: 14, right: 16, bottom: 30, left: 44 };

const PARAM_LABELS: Record<string, string> = {
  mu: "μ",
  omega: "ω",
  alpha: "α",
  beta: "β",
  gamma: "γ",
  nu: "ν",
};

export function VolLab() {
  const [key, setKey] = useState(FIT_KEYS[FIT_KEYS.length - 1]); // EGARCH-t: best AIC
  const fit = FITS[key];
  const bestAic = Math.min(...FIT_KEYS.map((k) => FITS[k].aic));

  const { path, yMax } = useMemo(() => {
    const vol = fit.condVol;
    const yMax = Math.ceil(Math.max(...vol)) + 0.5;
    const x = (i: number) => PAD.left + (i / (vol.length - 1)) * (W - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + ((yMax - v) / yMax) * (H - PAD.top - PAD.bottom);
    return { path: pathFrom(decimateMinMax(vol, 1600), x, y), yMax };
  }, [fit]);

  const x = (i: number) => PAD.left + (i / (fit.condVol.length - 1)) * (W - PAD.left - PAD.right);

  return (
    <section className="border-y border-hairline bg-paper">
      <div className="mx-auto max-w-5xl px-6 py-14 sm:py-16">
        <h2 className="font-display text-3xl font-semibold text-ink sm:text-4xl">
          Volatility lab
        </h2>
        <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-ink-secondary">
          Full-sample fits on {TICKER}{" "}
          daily log returns (percent), Student-t innovations. The
          asymmetric models agree: bad news moves tomorrow&apos;s variance far more than good news
          (GJR γ ≈ 0.22, EGARCH γ ≈ −0.17), and the tails are fat (ν ≈ 6).
        </p>

        <div className="mt-8 flex gap-2" role="radiogroup" aria-label="Fitted model">
          {FIT_KEYS.map((k) => (
            <button
              key={k}
              role="radio"
              aria-checked={k === key}
              onClick={() => setKey(k)}
              className={`border px-3 py-1.5 font-mono text-[13px] transition-colors ${
                k === key
                  ? "border-ink bg-ink text-panel"
                  : "border-hairline text-ink-secondary hover:border-hairline-strong"
              }`}
            >
              {k}
              {FITS[k].aic === bestAic ? " ★" : ""}
            </button>
          ))}
        </div>

        <div className="mt-5 border border-hairline bg-panel p-5">
          <p className="text-[13px] text-ink-secondary">
            Conditional volatility σ<sub>t</sub> (% per day), {DATES[0]} – {DATES[DATES.length - 1]}.
            ★ best AIC.
          </p>
          <svg viewBox={`0 0 ${W} ${H}`} className="mt-2 w-full" role="img" aria-label={`Conditional volatility of ${key} over the full sample with crisis windows shaded.`}>
            {CRISES.map((c) => {
              const a = dateIndex(DATES, c.from);
              const b = dateIndex(DATES, c.to);
              return (
                <g key={c.label}>
                  <rect x={x(a)} y={PAD.top} width={x(b) - x(a)} height={H - PAD.top - PAD.bottom} fill="var(--crisis)" />
                  <text x={(x(a) + x(b)) / 2} y={PAD.top + 14} textAnchor="middle" fontSize={11} className="fill-[var(--ink-muted)] font-mono">
                    {c.label}
                  </text>
                </g>
              );
            })}
            {[0, 2, 4, 6].filter((g) => g <= yMax).map((g) => (
              <g key={g}>
                <line x1={PAD.left} x2={W - PAD.right} y1={PAD.top + ((yMax - g) / yMax) * (H - PAD.top - PAD.bottom)} y2={PAD.top + ((yMax - g) / yMax) * (H - PAD.top - PAD.bottom)} stroke="var(--hairline)" strokeWidth={1} />
                <text x={PAD.left - 8} y={PAD.top + ((yMax - g) / yMax) * (H - PAD.top - PAD.bottom) + 4} textAnchor="end" fontSize={11} className="fill-[var(--ink-muted)] font-mono">
                  {g}%
                </text>
              </g>
            ))}
            {yearTicks(DATES, 2).map((t) => (
              <text key={t.label} x={x(t.i)} y={H - 8} textAnchor="middle" fontSize={11} className="fill-[var(--ink-muted)] font-mono">
                {t.label}
              </text>
            ))}
            <path d={path} fill="none" stroke="var(--accent)" strokeWidth={1.4} />
          </svg>
        </div>

        <div className="mt-5 overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="border-b-2 border-ink text-left text-[11px] uppercase tracking-wider text-ink-muted">
                {Object.keys(fit.params).map((p) => (
                  <th key={p} className="py-2 pr-4 text-right font-semibold first:text-left">
                    <span className="font-display text-sm normal-case italic">{PARAM_LABELS[p] ?? p}</span>
                  </th>
                ))}
                <th className="py-2 pr-4 text-right font-semibold">Persistence</th>
                <th className="py-2 pr-4 text-right font-semibold">Half-life</th>
                <th className="py-2 pr-4 text-right font-semibold">AIC</th>
                <th className="py-2 text-right font-semibold">BIC</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular">
              <tr>
                {Object.values(fit.params).map((v, i) => (
                  <td key={i} className="py-2.5 pr-4 text-right text-ink-secondary first:text-left">
                    {v.toFixed(4)}
                  </td>
                ))}
                <td className="py-2.5 pr-4 text-right text-ink-secondary">{fit.persistence.toFixed(4)}</td>
                <td className="py-2.5 pr-4 text-right text-ink-secondary">{fit.halflife.toFixed(1)}d</td>
                <td className="py-2.5 pr-4 text-right text-ink-secondary">{fit.aic.toFixed(1)}</td>
                <td className="py-2.5 text-right text-ink-secondary">{fit.bic.toFixed(1)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
