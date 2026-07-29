import { LINKS } from "./Masthead";

const NOTES = [
  {
    title: "Estimation",
    body: "Adjusted-close prices → percent log returns. Constrained MLE via unconstrained reparameterization; robust (Bollerslev-Wooldridge) standard errors; Ljung–Box diagnostics on z and z². VaR uses a zero conditional mean — the conservative risk-management convention.",
  },
  {
    title: "Backtest protocol",
    body: "1,500-day trailing window, re-estimated every 10 days with warm-started optimization; between refits, parameters are held fixed and only the variance recursion filters forward. Kupiec tests the violation count; Christoffersen additionally tests that violations don't cluster.",
  },
  {
    title: "What this page recomputes",
    body: "The VaR forecasts were produced by the Python library (a single reproducible run; figures shift slightly with data vintage). Violation counts and both coverage tests are recomputed client-side from the embedded series — the TypeScript port is unit-tested to reproduce the library's statistics to 10⁻³.",
  },
];

export function Methodology() {
  return (
    <section className="bg-panel">
      <div className="mx-auto max-w-5xl px-6 py-14 sm:py-16">
        <h2 className="font-display text-3xl font-semibold text-ink sm:text-4xl">Notes</h2>
        <div className="mt-8 grid gap-8 sm:grid-cols-3">
          {NOTES.map((n) => (
            <div key={n.title}>
              <h3 className="font-display text-lg font-semibold text-ink">{n.title}</h3>
              <p className="mt-2 text-[13.5px] leading-relaxed text-ink-secondary">{n.body}</p>
            </div>
          ))}
        </div>

        <div className="mt-12 flex flex-wrap gap-3">
          <a
            href={LINKS.repo}
            target="_blank"
            rel="noreferrer"
            className="border border-ink bg-ink px-5 py-2.5 text-[14px] font-medium text-panel transition-colors hover:bg-accent hover:border-accent"
          >
            Source, tests &amp; notebooks ↗
          </a>
          <a
            href={LINKS.portfolio}
            target="_blank"
            rel="noreferrer"
            className="border border-hairline-strong px-5 py-2.5 text-[14px] text-ink-secondary transition-colors hover:border-ink hover:text-ink"
          >
            More projects — Utsav Patel ↗
          </a>
        </div>
      </div>
      <footer className="border-t border-hairline bg-paper">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-2 px-6 py-5 font-mono text-[11px] text-ink-muted">
          <span>volkit · demo of github.com/utsavp257/volkit</span>
          <span>research/educational use · not investment advice</span>
        </div>
      </footer>
    </section>
  );
}
