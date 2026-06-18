"""M5 deliverable: fit GARCH-family models to the S&P 500 and plot conditional
volatility over the 2008 and 2020 crises. Saves docs/cond_vol.png.

Run:  python examples/fit_sp500.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from volkit import EGARCH, GARCH, GJRGARCH  # noqa: E402
from volkit.data import load_prices, to_log_returns  # noqa: E402

TICKER = "^GSPC"
START = "2004-01-01"
ANNUALIZE = np.sqrt(252.0)  # daily percent vol -> annualized percent vol
CRISES = [("2007-10-01", "2009-06-30", "GFC"), ("2020-02-15", "2020-05-31", "COVID")]
OUT = Path("docs/cond_vol.png")


def main() -> None:
    prices = load_prices(TICKER, start=START)
    dates = pd.DatetimeIndex(prices.index[1:])
    r = to_log_returns(prices)  # percent log returns
    print(f"Loaded {len(r)} daily returns for {TICKER} since {START}\n")

    models = {
        "GARCH-t": GARCH(1, 1, dist="t"),
        "GJR-t": GJRGARCH(dist="t"),
        "EGARCH-t": EGARCH(dist="t"),
    }
    fits = {}
    for name, m in models.items():
        res = m.fit(r)
        fits[name] = res
        print(f"=== {name} ===")
        print(res.summary())
        print()

    print(f"{'model':>10} {'loglik':>12} {'AIC':>12} {'BIC':>12} "
          f"{'persist.':>10} {'half-life':>10}")
    for name, res in fits.items():
        print(f"{name:>10} {res.loglik:12.2f} {res.aic():12.2f} {res.bic():12.2f} "
              f"{res.persistence():10.4f} {res.half_life():10.1f}")
    best = min(fits, key=lambda k: fits[k].aic())
    print(f"\nBest by AIC: {best}")

    # ---- plot annualized conditional volatility ----
    fig, ax = plt.subplots(figsize=(12, 5))
    for name, res in fits.items():
        ax.plot(dates, res.conditional_volatility * ANNUALIZE, lw=0.8, label=name)
    for lo, hi, lbl in CRISES:
        ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="grey", alpha=0.15)
        ax.text(pd.Timestamp(lo), ax.get_ylim()[1] * 0.92, f" {lbl}",
                fontsize=9, color="dimgrey")
    ax.set_title(f"{TICKER} — GARCH-family annualized conditional volatility")
    ax.set_ylabel("annualized volatility (%)")
    ax.set_xlabel("date")
    ax.legend(loc="upper right")
    ax.margins(x=0)
    fig.tight_layout()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=120)
    print(f"\nSaved figure -> {OUT}")


if __name__ == "__main__":
    main()
