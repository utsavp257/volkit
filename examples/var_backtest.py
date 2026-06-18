"""M8 deliverable: rolling out-of-sample VaR backtest and the comparison table.

Compares GARCH-skewt and GARCH-t against two cheap baselines (historical
simulation and EWMA/RiskMetrics) over the same out-of-sample window, at the 5%
and 1% VaR levels, with Kupiec and Christoffersen backtests. Saves an
exceptions plot to docs/var_exceptions.png.

Run:  python examples/var_backtest.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from volkit import GARCH  # noqa: E402
from volkit.data import load_prices, to_log_returns  # noqa: E402
from volkit.risk.benchmarks import ewma_var, historical_var  # noqa: E402
from volkit.risk.engine import backtest_var_series, rolling_backtest  # noqa: E402

TICKER = "^GSPC"
START = "2004-01-01"
WINDOW = 1500            # ~6y trailing window for stable tail estimation
REFIT_EVERY = 10
ALPHAS = (0.05, 0.01)
OUT = Path("docs/var_exceptions.png")

# VaR uses a zero conditional mean: the standard, conservative risk-management
# choice (we do not let an estimated positive drift shrink the loss forecast).


def main() -> None:
    prices = load_prices(TICKER, start=START)
    dates = pd.DatetimeIndex(prices.index[1:])
    r = to_log_returns(prices)
    print(f"Loaded {len(r)} returns for {TICKER}; out-of-sample from index "
          f"{WINDOW} ({len(r) - WINDOW} days)\n")

    garch_models = {
        "GARCH-skewt": lambda: GARCH(1, 1, dist="skewt", mean="zero"),
        "GARCH-t": lambda: GARCH(1, 1, dist="t", mean="zero"),
    }
    order = ["GARCH-skewt", "GARCH-t", "EWMA (RiskMetrics)", "Historical sim"]
    reports: dict[tuple[str, float], object] = {}

    for alpha in ALPHAS:
        for name, make in garch_models.items():
            print(f"  rolling backtest: {name} @ {alpha:.0%} ...")
            reports[(name, alpha)] = rolling_backtest(
                r, make(), alpha=alpha, window=WINDOW,
                refit_every=REFIT_EVERY, index=dates, label=name,
            )
        ev = ewma_var(r, alpha, window=WINDOW)
        reports[("EWMA (RiskMetrics)", alpha)] = backtest_var_series(
            r, ev, alpha, WINDOW, "EWMA (RiskMetrics)", dates)
        hv = historical_var(r, alpha, WINDOW)
        reports[("Historical sim", alpha)] = backtest_var_series(
            r, hv, alpha, WINDOW, "Historical sim", dates)

    _print_tables(reports, order)
    _plot_exceptions(reports[("GARCH-skewt", 0.05)])


def _print_tables(reports, order) -> None:
    for alpha in ALPHAS:
        print(f"\n=== VaR backtest comparison @ {alpha:.0%} "
              f"(out-of-sample {TICKER}) ===")
        print(f"{'model':>20} {'viol':>6} {'exp':>7} {'rate':>7} "
              f"{'Kupiec p':>9} {'Christ. p':>10}  verdict")
        for name in order:
            rep = reports[(name, alpha)]
            res = rep.result
            rate = res.n_violations / res.n_obs
            ok = res.kupiec_pvalue > 0.05 and res.christoffersen_pvalue > 0.05
            print(f"{name:>20} {res.n_violations:6d} {res.expected:7.1f} "
                  f"{rate:6.2%} {res.kupiec_pvalue:9.4f} "
                  f"{res.christoffersen_pvalue:10.4f}  "
                  f"{'PASS' if ok else 'FAIL'}")

    # markdown for the README headline table (5%)
    print("\n--- README table (5%) ---")
    print("| Model | 5% VaR violations (exp.) | Kupiec p | Christoffersen p |")
    print("|-------|--------------------------|----------|------------------|")
    for name in order:
        res = reports[(name, 0.05)].result
        print(f"| {name} | {res.n_violations} ({res.expected:.0f}) | "
              f"{res.kupiec_pvalue:.3f} | {res.christoffersen_pvalue:.3f} |")


def _plot_exceptions(rep) -> None:
    idx = pd.DatetimeIndex(rep.index)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(idx, rep.returns, lw=0.5, color="0.6", label="daily return")
    ax.plot(idx, -rep.var, lw=1.0, color="C0",
            label=f"{rep.label} VaR ({rep.alpha:.0%})")
    breach = rep.hits.astype(bool)
    ax.scatter(idx[breach], rep.returns[breach], s=14, color="crimson",
               zorder=3, label=f"violations ({int(rep.hits.sum())})")
    ax.set_title(f"{TICKER} — {rep.label} {rep.alpha:.0%} VaR exceptions "
                 f"(out-of-sample)")
    ax.set_ylabel("daily log return (%)")
    ax.set_xlabel("date")
    ax.legend(loc="lower left", ncol=3)
    ax.margins(x=0)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"\nSaved figure -> {OUT}")


if __name__ == "__main__":
    main()
