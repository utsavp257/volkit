"""M8 deliverable: rolling out-of-sample VaR backtest and the comparison table.

TODO(impl):
  1. rolling/expanding window over >=10y daily returns
  2. at each step: refit (every k days), one-step VaR at 1% and 5%
  3. record hits; run Kupiec + Christoffersen for GARCH-t vs historical vs EWMA
  4. print the comparison table and save docs/var_exceptions.png
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
