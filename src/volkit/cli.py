"""Command-line interface: `volkit fit ...` and `volkit backtest ...`."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="volkit")
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit", help="fit a GARCH-family model to a ticker")
    f.add_argument("--ticker", required=True)
    f.add_argument("--model", choices=["garch", "gjr", "egarch"], default="garch")
    f.add_argument("--dist", choices=["normal", "t"], default="normal")
    f.add_argument("--start", default=None)
    f.add_argument("--end", default=None)

    b = sub.add_parser("backtest", help="rolling VaR backtest")
    b.add_argument("--ticker", required=True)
    b.add_argument("--alpha", type=float, default=0.05)
    b.add_argument("--window", type=int, default=1000)

    args = parser.parse_args(argv)
    # TODO(impl): dispatch to data.load_returns + model.fit + res.summary(),
    # or to the rolling backtest loop. Print a readable report.
    raise NotImplementedError(f"command {args.command!r} not implemented yet")


if __name__ == "__main__":
    raise SystemExit(main())
