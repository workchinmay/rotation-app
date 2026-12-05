"""Free approximate Relative Rotation Graph for NSE sectors vs Nifty 50.

Install once:  pip install pandas matplotlib yfinance
Run:           python rrg.py              (weekly, downloads from Yahoo Finance)
               python rrg.py --daily
               python rrg.py --csv my.csv (columns: Date, NIFTY, then one per stock/sector)
"""
import argparse
import sys

import matplotlib.pyplot as plt
import pandas as pd

BENCHMARK = "NIFTY"
# Yahoo Finance symbols. Add stocks like "RELIANCE": "RELIANCE.NS"
SYMBOLS = {
    BENCHMARK: "^NSEI",
    "BANK": "^NSEBANK",
    "IT": "^CNXIT",
    "AUTO": "^CNXAUTO",
    "PHARMA": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "METAL": "^CNXMETAL",
    "REALTY": "^CNXREALTY",
    "ENERGY": "^CNXENERGY",
    "MEDIA": "^CNXMEDIA",
    "PSUBANK": "^CNXPSUBANK",
}
WINDOW = 14  # look-back periods
TAIL = 6     # points shown in each tail


def download():
    import yfinance as yf
    data = yf.download(list(SYMBOLS.values()), period="3y", auto_adjust=True,
                       progress=False)["Close"]
    return data.rename(columns={v: k for k, v in SYMBOLS.items()})


def zscore(x):
    r = x.rolling(WINDOW)
    return 100 + (x - r.mean()) / r.std()


def rrg(prices):
    """Approximation only: not the proprietary JdK RS-Ratio / RS-Momentum."""
    rs = prices.drop(columns=BENCHMARK).div(prices[BENCHMARK], axis=0)
    ratio = zscore(rs)
    momentum = zscore(ratio.diff())
    return ratio, momentum


def quadrant(x, y):
    if x >= 100:
        return "Leading" if y >= 100 else "Weakening"
    return "Improving" if y >= 100 else "Lagging"


def plot(ratio, momentum, daily, last_date):
    fig, ax = plt.subplots(figsize=(10, 10))
    points, skipped = {}, []
    for name in ratio.columns:
        tail = pd.DataFrame({"x": ratio[name], "y": momentum[name]}).tail(TAIL)
        if len(tail) < TAIL or tail.isna().any().any():
            skipped.append(name)
            continue
        line, = ax.plot(tail.x, tail.y, marker=".", linewidth=1.5)
        x, y = tail.iloc[-1]
        ax.scatter(x, y, s=80, color=line.get_color())
        ax.annotate(name, (x, y), xytext=(6, 4), textcoords="offset points")
        points[name] = (x, y)
    if not points:
        raise ValueError("Not enough data. Need at least about 35 periods per symbol.")

    lim = max(abs(v - 100) for line in ax.lines for v in
              list(line.get_xdata()) + list(line.get_ydata())) * 1.15
    lo, hi = 100 - lim, 100 + lim
    for x0, y0, color, label, tx, ty, ha in [
        (100, 100, "green", "LEADING", hi, hi, "right"),
        (100, lo, "gold", "WEAKENING", hi, lo, "right"),
        (lo, lo, "red", "LAGGING", lo, lo, "left"),
        (lo, 100, "blue", "IMPROVING", lo, hi, "left"),
    ]:
        ax.add_patch(plt.Rectangle((x0, y0), lim, lim, color=color, alpha=0.08))
        ax.text(tx, ty, f" {label} ", color="dimgray", ha=ha,
                va="top" if ty == hi else "bottom")
    ax.axhline(100, color="gray", linewidth=0.8)
    ax.axvline(100, color="gray", linewidth=0.8)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Relative strength (approx.)",
           ylabel="Momentum (approx.)")
    period = "Daily" if daily else "Weekly"
    ax.set_title(f"{period} rotation vs {BENCHMARK}, data to {last_date:%d %b %Y}")
    fig.tight_layout()
    return fig, points, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--daily", action="store_true")
    args = ap.parse_args()

    if args.csv:
        prices = pd.read_csv(args.csv, index_col=0, parse_dates=True)
    else:
        prices = download()
    if BENCHMARK not in prices or prices[BENCHMARK].dropna().empty:
        sys.exit("No benchmark (NIFTY) data. Check internet or CSV columns.")

    prices = prices.sort_index().dropna(subset=[BENCHMARK])
    last_date = prices.index[-1]
    if not args.daily:
        prices = prices.resample("W-FRI").last().dropna(subset=[BENCHMARK])

    ratio, momentum = rrg(prices)

    try:
        fig, points, skipped = plot(ratio, momentum, args.daily, last_date)
    except ValueError as e:
        sys.exit(str(e))
    fig.savefig("rrg.png", dpi=130)

    for name, (x, y) in points.items():
        print(f"{name:12} {x:7.2f} {y:7.2f}  {quadrant(x, y)}")
    if skipped:
        print("Skipped (missing data):", ", ".join(skipped))
    print("Saved rrg.png")


if __name__ == "__main__":
    main()
