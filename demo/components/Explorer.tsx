"use client";

import { useMemo, useRef, useState } from "react";
import {
  Alpha,
  CRISES,
  MODELS,
  ModelKey,
  OOS_DATES,
  OOS_RETURNS,
  REFIT_EVERY,
  TICKER,
  WINDOW,
  getBacktest,
} from "@/lib/data";
import { backtest, computeHits } from "@/lib/risk";
import { dateIndex, decimateMinMax, pathFrom, yearTicks } from "@/lib/chart";

const W = 880;
const H = 380;
const PAD = { top: 14, right: 16, bottom: 46, left: 44 };

function ExceptionTimeline({ model, alpha }: { model: ModelKey; alpha: Alpha }) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoverI, setHoverI] = useState<number | null>(null);

  const varSeries = getBacktest(model, alpha).var;
  const meta = MODELS.find((m) => m.key === model)!;
  const n = OOS_RETURNS.length;

  const { retPath, varPath, hits, yMin, yMax } = useMemo(() => {
    const yMin = Math.floor(Math.min(...OOS_RETURNS, ...varSeries.map((v) => -v))) - 1;
    const yMax = Math.ceil(Math.max(...OOS_RETURNS)) + 1;
    const x = (i: number) => PAD.left + (i / (n - 1)) * (W - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + ((yMax - v) / (yMax - yMin)) * (H - PAD.top - PAD.bottom);
    return {
      retPath: pathFrom(decimateMinMax(OOS_RETURNS, 1600), x, y),
      varPath: pathFrom(decimateMinMax(varSeries.map((v) => -v), 800), x, y),
      hits: computeHits(OOS_RETURNS, varSeries),
      yMin,
      yMax,
    };
  }, [varSeries, n]);

  const x = (i: number) => PAD.left + (i / (n - 1)) * (W - PAD.left - PAD.right);
  const y = (v: number) => PAD.top + ((yMax - v) / (yMax - yMin)) * (H - PAD.top - PAD.bottom);

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect) return;
    const px = ((e.clientX - rect.left) / rect.width) * W;
    const i = Math.round(((px - PAD.left) / (W - PAD.left - PAD.right)) * (n - 1));
    setHoverI(i >= 0 && i < n ? i : null);
  };

  return (
    <div>
      <div className="flex items-baseline justify-between">
        <p className="text-[13px] text-ink-secondary">
          Realized {TICKER} returns vs the {meta.short} one-step {Math.round(alpha * 100)}% VaR
          frontier. <span style={{ color: "var(--fail)" }}>Ticks</span> mark violations.
        </p>
        <span className="font-mono text-[11px] text-ink-muted tabular">
          {hoverI != null
            ? `${OOS_DATES[hoverI]} · r ${OOS_RETURNS[hoverI].toFixed(2)}% · VaR ${varSeries[hoverI].toFixed(2)}%`
            : "hover for day detail"}
        </span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="mt-2 w-full"
        role="img"
        aria-label={`Out-of-sample returns and ${meta.short} VaR at the ${Math.round(alpha * 100)} percent level, with violations marked.`}
        onMouseMove={onMove}
        onMouseLeave={() => setHoverI(null)}
      >
        {CRISES.map((c) => {
          const a = dateIndex(OOS_DATES, c.from);
          const b = dateIndex(OOS_DATES, c.to);
          if (a >= b) return null;
          return (
            <g key={c.label}>
              <rect
                x={x(a)}
                y={PAD.top}
                width={x(b) - x(a)}
                height={H - PAD.top - PAD.bottom}
                fill="var(--crisis)"
              />
              <text
                x={(x(a) + x(b)) / 2}
                y={PAD.top + 14}
                textAnchor="middle"
                fontSize={11}
                className="fill-[var(--ink-muted)] font-mono"
              >
                {c.label}
              </text>
            </g>
          );
        })}

        {[yMin, 0, yMax].map((g) => (
          <g key={g}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y(g)} y2={y(g)} stroke="var(--hairline)" strokeWidth={1} />
            <text x={PAD.left - 8} y={y(g) + 4} textAnchor="end" fontSize={11} className="fill-[var(--ink-muted)] font-mono">
              {g}%
            </text>
          </g>
        ))}
        {yearTicks(OOS_DATES, 2).map((t) => (
          <text key={t.label} x={x(t.i)} y={H - PAD.bottom + 14} textAnchor="middle" fontSize={11} className="fill-[var(--ink-muted)] font-mono">
            {t.label}
          </text>
        ))}

        <path d={retPath} fill="none" stroke="var(--hairline-strong)" strokeWidth={0.8} />
        <path d={varPath} fill="none" stroke={meta.cssVar} strokeWidth={1.8} />

        {hits.map((h, i) =>
          h ? (
            <line
              key={i}
              x1={x(i)}
              x2={x(i)}
              y1={H - PAD.bottom + 20}
              y2={H - PAD.bottom + 30}
              stroke="var(--fail)"
              strokeWidth={1}
            />
          ) : null,
        )}
        <text x={PAD.left - 8} y={H - PAD.bottom + 29} textAnchor="end" fontSize={9} className="fill-[var(--ink-muted)] font-mono">
          VIOL.
        </text>

        {hoverI != null ? (
          <line x1={x(hoverI)} x2={x(hoverI)} y1={PAD.top} y2={H - PAD.bottom} stroke="var(--ink-muted)" strokeWidth={1} strokeDasharray="3 3" />
        ) : null}
      </svg>
    </div>
  );
}

function VerdictChip({ pass }: { pass: boolean }) {
  return (
    <span
      className="border px-1.5 py-0.5 font-mono text-[11px] font-semibold"
      style={{
        color: pass ? "var(--pass)" : "var(--fail)",
        borderColor: pass ? "var(--pass)" : "var(--fail)",
      }}
    >
      {pass ? "PASS" : "FAIL"}
    </span>
  );
}

export function Explorer() {
  const [model, setModel] = useState<ModelKey>("GARCH-skewt");
  const [alpha, setAlpha] = useState<Alpha>(0.05);

  const verdict = useMemo(
    () => backtest(OOS_RETURNS, getBacktest(model, alpha).var, alpha),
    [model, alpha],
  );
  const table = useMemo(
    () => MODELS.map((m) => ({ m, v: backtest(OOS_RETURNS, getBacktest(m.key, alpha).var, alpha) })),
    [alpha],
  );

  return (
    <section id="explorer" className="bg-panel">
      <div className="mx-auto max-w-5xl px-6 py-14 sm:py-16">
        <h2 className="font-display text-3xl font-semibold text-ink sm:text-4xl">
          The backtest, live
        </h2>
        <p className="mt-3 max-w-3xl text-[15px] leading-relaxed text-ink-secondary">
          Rolling one-step VaR over {verdict.nObs.toLocaleString("en-US")} out-of-sample days
          ({WINDOW.toLocaleString("en-US")}-day trailing window, re-estimated every {REFIT_EVERY}{" "}
          days, zero conditional mean). The forecasts below come from the library; the violation
          counts and both coverage tests are{" "}
          <span className="text-ink">recomputed in your browser</span> — the same statistics, unit-tested
          against the Python results.
        </p>

        <div className="mt-8 flex flex-wrap items-center justify-between gap-4">
          <div role="radiogroup" aria-label="Model" className="flex flex-wrap gap-2">
            {MODELS.map((m) => {
              const active = m.key === model;
              return (
                <button
                  key={m.key}
                  role="radio"
                  aria-checked={active}
                  onClick={() => setModel(m.key)}
                  className={`flex items-center gap-2 border px-3 py-1.5 text-[13px] transition-colors ${
                    active
                      ? "border-ink bg-panel-tint text-ink"
                      : "border-hairline text-ink-secondary hover:border-hairline-strong"
                  }`}
                >
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: m.cssVar }} aria-hidden />
                  {m.short}
                  <span className="font-mono text-[10px] text-ink-muted">{m.kind}</span>
                </button>
              );
            })}
          </div>
          <div role="radiogroup" aria-label="VaR level" className="flex border border-hairline">
            {([0.05, 0.01] as const).map((a) => (
              <button
                key={a}
                role="radio"
                aria-checked={alpha === a}
                onClick={() => setAlpha(a)}
                className={`px-4 py-1.5 font-mono text-[13px] transition-colors ${
                  alpha === a ? "bg-ink text-panel" : "text-ink-secondary hover:text-ink"
                }`}
              >
                {Math.round(a * 100)}% VaR
              </button>
            ))}
          </div>
        </div>

        <div className="mt-6 border border-hairline bg-panel p-5">
          <ExceptionTimeline model={model} alpha={alpha} />
        </div>

        <div className="mt-6 grid gap-px border border-hairline bg-hairline sm:grid-cols-3">
          <div className="bg-panel px-5 py-4">
            <p className="text-[12px] uppercase tracking-wider text-ink-muted">Violations</p>
            <p className="mt-1 font-mono text-2xl text-ink tabular">
              {verdict.nViolations}
              <span className="text-sm text-ink-muted"> / {verdict.expected.toFixed(0)} expected</span>
            </p>
            <p className="mt-1 font-mono text-[12px] text-ink-secondary tabular">
              rate {(verdict.rate * 100).toFixed(2)}% · nominal {(alpha * 100).toFixed(0)}%
            </p>
          </div>
          <div className="bg-panel px-5 py-4">
            <p className="text-[12px] uppercase tracking-wider text-ink-muted">
              Kupiec · unconditional coverage
            </p>
            <p className="mt-1 font-mono text-2xl text-ink tabular">
              p = {verdict.kupiec.pValue.toFixed(3)}
            </p>
            <p className="mt-1.5 flex items-center gap-2 font-mono text-[12px] text-ink-secondary tabular">
              LR = {verdict.kupiec.stat.toFixed(2)} <VerdictChip pass={verdict.kupiec.pass} />
            </p>
          </div>
          <div className="bg-panel px-5 py-4">
            <p className="text-[12px] uppercase tracking-wider text-ink-muted">
              Christoffersen · conditional coverage
            </p>
            <p className="mt-1 font-mono text-2xl text-ink tabular">
              p = {verdict.christoffersen.pValue.toFixed(3)}
            </p>
            <p className="mt-1.5 flex items-center gap-2 font-mono text-[12px] text-ink-secondary tabular">
              LR = {verdict.christoffersen.stat.toFixed(2)}{" "}
              <VerdictChip pass={verdict.christoffersen.pass} />
            </p>
          </div>
        </div>

        <table className="mt-8 w-full text-[13px]">
          <caption className="pb-2 text-left font-display text-lg font-semibold text-ink">
            All four models at the {Math.round(alpha * 100)}% level
          </caption>
          <thead>
            <tr className="border-b-2 border-ink text-left text-[11px] uppercase tracking-wider text-ink-muted">
              <th className="py-2 font-semibold">Model</th>
              <th className="py-2 text-right font-semibold">Violations (exp.)</th>
              <th className="py-2 text-right font-semibold">Rate</th>
              <th className="py-2 text-right font-semibold">Kupiec p</th>
              <th className="py-2 text-right font-semibold">Christ. p</th>
              <th className="py-2 text-right font-semibold">Verdict</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular">
            {table.map(({ m, v }) => (
              <tr
                key={m.key}
                onClick={() => setModel(m.key)}
                className={`cursor-pointer border-b border-hairline transition-colors hover:bg-panel-tint ${
                  m.key === model ? "bg-panel-tint" : ""
                }`}
              >
                <td className="py-2.5 font-sans text-ink">
                  <span className="mr-2 inline-block h-2.5 w-2.5 rounded-full align-middle" style={{ background: m.cssVar }} aria-hidden />
                  {m.key}
                </td>
                <td className="py-2.5 text-right text-ink-secondary">
                  {v.nViolations} ({v.expected.toFixed(0)})
                </td>
                <td className="py-2.5 text-right text-ink-secondary">{(v.rate * 100).toFixed(2)}%</td>
                <td className="py-2.5 text-right text-ink-secondary">{v.kupiec.pValue.toFixed(3)}</td>
                <td className="py-2.5 text-right text-ink-secondary">{v.christoffersen.pValue.toFixed(3)}</td>
                <td className="py-2.5 text-right">
                  <VerdictChip pass={v.pass} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-[13px] leading-relaxed text-ink-secondary">
          GARCH-skewt is the only model that passes both tests at both levels. EWMA&apos;s thin
          Gaussian tails under-estimate the 1% loss; historical simulation reacts so slowly that
          its violations cluster in crises — right average count, decisive Christoffersen failure.
        </p>
      </div>
    </section>
  );
}
