const LINKS = {
  repo: "https://github.com/utsavp257/volkit",
  portfolio: "https://portfolio-omega-jade-rduf7isksu.vercel.app",
};

const STATS = [
  { value: "4,000+", label: "out-of-sample trading days" },
  { value: "3 × 3", label: "models × innovation distributions" },
  { value: "≤1e-3", label: "parameter agreement vs arch oracle" },
  { value: "2", label: "coverage tests, recomputed live below" },
];

export { LINKS };

export function Masthead() {
  return (
    <header className="bg-panel">
      <div className="mx-auto max-w-5xl px-6 pb-12 pt-14 sm:pt-20">
        <div className="flex items-baseline justify-between gap-4">
          <p className="font-mono text-xs tracking-widest text-ink-muted">
            QUANTITATIVE RISK · WORKING DEMO
          </p>
          <a
            href={LINKS.repo}
            target="_blank"
            rel="noreferrer"
            className="font-mono text-xs text-ink-secondary underline decoration-hairline-strong underline-offset-4 hover:text-accent"
          >
            source ↗
          </a>
        </div>

        <h1 className="mt-6 font-display text-6xl font-semibold tracking-tight text-ink sm:text-7xl">
          volkit
        </h1>
        <p className="mt-2 font-display text-xl italic text-ink-secondary sm:text-2xl">
          GARCH-family volatility &amp; Value-at-Risk backtesting, implemented from scratch.
        </p>

        <div className="double-rule mt-8" aria-hidden />

        <p className="mt-8 max-w-3xl text-[16px] leading-relaxed text-ink-secondary">
          <span className="font-display text-lg font-semibold text-ink">Abstract.&nbsp;</span>
          volkit estimates GARCH(1,1), GJR-GARCH and EGARCH by hand-coded constrained maximum
          likelihood — Gaussian, Student-t and Hansen (1994) skewed-t innovations,
          Numba-accelerated recursions, robust standard errors — and validates every estimator
          against the <code className="font-mono text-[14px]">arch</code>{" "}
          library, used strictly
          as a testing oracle. Its rolling risk engine backtests one-step VaR and Expected
          Shortfall on the S&amp;P 500 with Kupiec and Christoffersen coverage tests.{" "}
          <span className="text-ink">
            On this page the same tests run live in your browser
          </span>{" "}
          on the library&apos;s actual out-of-sample forecasts.
        </p>

        <dl className="mt-10 grid grid-cols-2 gap-px border border-hairline bg-hairline sm:grid-cols-4">
          {STATS.map((s) => (
            <div key={s.label} className="bg-panel-tint px-5 py-4">
              <dd className="font-mono text-xl font-medium text-ink tabular">{s.value}</dd>
              <dt className="mt-1 text-[13px] leading-snug text-ink-secondary">{s.label}</dt>
            </div>
          ))}
        </dl>
      </div>
    </header>
  );
}
