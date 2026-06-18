"""Command-line interface: ``volkit fit ...`` and ``volkit backtest ...``."""
from __future__ import annotations

import argparse

MODELS = {"garch": "GARCH", "gjr": "GJRGARCH", "egarch": "EGARCH"}


def _build_model(name: str, dist: str):
    from volkit import EGARCH, GARCH, GJRGARCH

    if name == "garch":
        return GARCH(1, 1, dist=dist)
    if name == "gjr":
        return GJRGARCH(dist=dist)
    if name == "egarch":
        return EGARCH(dist=dist)
    raise ValueError(f"unknown model {name!r}")


def _cmd_fit(args) -> int:
    from volkit.data import load_returns

    r = load_returns(args.ticker, start=args.start, end=args.end)
    model = _build_model(args.model, args.dist)
    res = model.fit(r)
    print(f"\nFitted {MODELS[args.model]}({args.dist}) to {args.ticker}  "
          f"[{len(r)} returns]\n")
    print(res.summary())
    fc = res.forecast(args.horizon)
    print(f"\n{args.horizon}-step variance forecast:")
    print("  " + "  ".join(f"{v:.4f}" for v in fc))
    print(f"  -> annualized vol (252d) next day: "
          f"{(fc[0] ** 0.5) * (252 ** 0.5):.2f}%")
    return 0


def _cmd_backtest(args) -> int:
    from volkit.data import load_returns
    from volkit.risk.engine import rolling_backtest

    r = load_returns(args.ticker, start=args.start, end=args.end)
    model = _build_model(args.model, args.dist)
    report = rolling_backtest(
        r, model, alpha=args.alpha, window=args.window, refit_every=args.refit_every
    )
    print(report.to_text(title=f"{args.ticker}  {MODELS[args.model]}({args.dist})  "
                               f"VaR {args.alpha:.0%}"))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="volkit")
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fit", help="fit a GARCH-family model to a ticker")
    f.add_argument("--ticker", required=True)
    f.add_argument("--model", choices=list(MODELS), default="garch")
    f.add_argument("--dist", choices=["normal", "t", "skewt"], default="normal")
    f.add_argument("--start", default=None)
    f.add_argument("--end", default=None)
    f.add_argument("--horizon", type=int, default=10)
    f.set_defaults(func=_cmd_fit)

    b = sub.add_parser("backtest", help="rolling out-of-sample VaR backtest")
    b.add_argument("--ticker", required=True)
    b.add_argument("--model", choices=list(MODELS), default="garch")
    b.add_argument("--dist", choices=["normal", "t", "skewt"], default="skewt")
    b.add_argument("--alpha", type=float, default=0.05)
    b.add_argument("--window", type=int, default=1000)
    b.add_argument("--refit-every", dest="refit_every", type=int, default=10)
    b.add_argument("--start", default=None)
    b.add_argument("--end", default=None)
    b.set_defaults(func=_cmd_backtest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
