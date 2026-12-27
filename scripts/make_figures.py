"""Draw the three README figures from the committed daily aggregates (no market data needed).

Reads outputs/exploratory/ (daily/, days/, tables.json). Writes
  figures/results.png      daily savings, and the mean saving of each policy
  figures/latency.png      saving by assumed latency, pooled and by contract
  figures/how_it_works.png schematic of the replay (not data)
Nothing is re-estimated here.

usage: python -B scripts/make_figures.py     (needs matplotlib)
"""
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from xr_tables import H1, MAIN, load, series  # noqa: E402

BLUE, PALE, INK, MUTED, GREY, GRID = "#1f6fd1", "#dbe8f9", "#16202c", "#5d6875", "#a3acb6", "#e8ebee"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.unicode_minus": True})


def style(ax, grid=None):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=6)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def heading(fig, title, sub):
    h = fig.get_figheight()
    fig.text(0.03, 1 - 0.30 / h, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.03, 1 - 0.68 / h, sub, fontsize=11.5, color=MUTED, va="top")


def save(fig, name):
    fig.savefig(ROOT / "figures" / name, dpi=200, facecolor="white")
    plt.close(fig)


def results(d, t):
    fig = plt.figure(figsize=(11, 5.6))
    heading(fig, "Reading the order book beats sending at once, on every test day",
            f"Saving per order versus sending immediately, in ticks. {t['n_days']} test days, ADA, XRP and DOGE, "
            "10 s limit, 100 ms latency.")
    ax = fig.add_axes([0.06, 0.09, 0.43, 0.60])
    dp, fixed = series(d, H1, "dp", "both"), series(d, H1, "fixed_wait_50", "both")
    x = pd.to_datetime(dp.index)
    ax.vlines(x, 0, dp.to_numpy(), color=PALE, linewidth=2.2)
    ax.plot(x, dp.to_numpy(), "o", color=BLUE, markersize=4.2)
    ax.plot(pd.to_datetime(fixed.index), fixed.to_numpy(), "o", color=GREY, markersize=2.6)
    ax.axhline(0, color=GREY, linewidth=1, zorder=0)
    ax.set_ylim(-0.045, 0.58)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    style(ax, "y")
    ax.set_title("Each day's average", loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=26)
    ax.plot([0.012], [1.045], "o", color=BLUE, markersize=6, transform=ax.transAxes, clip_on=False)
    ax.text(0.035, 1.045, "Dynamic programming", transform=ax.transAxes, va="center", fontsize=10.5, color=MUTED)
    ax.plot([0.40], [1.045], "o", color=GREY, markersize=5, transform=ax.transAxes, clip_on=False)
    ax.text(0.423, 1.045, "Fixed 5 s wait", transform=ax.transAxes, va="center", fontsize=10.5, color=MUTED)

    ax = fig.add_axes([0.72, 0.09, 0.24, 0.60])
    rows = [("dp", "Dynamic programming", BLUE), ("threshold", "One-parameter threshold", BLUE),
            ("myopic", "One-step look-ahead", BLUE), ("random", "Random time", GREY), ("fixed_wait_50", "Fixed 5 s wait", GREY)]
    for i, (k, name, c) in enumerate(rows):
        s, y = t["main"][f"{k}|both"]["tick"], len(rows) - 1 - i
        m, (lo, hi) = s["mean"], s["boot20_ci95"]
        ax.barh(y, m, height=0.42, color=c, alpha=0.9 if c == BLUE else 1)
        if c == BLUE:
            ax.plot([lo, hi], [y, y], color=INK, linewidth=1.4)
            for e in (lo, hi):
                ax.plot([e, e], [y - 0.09, y + 0.09], color=INK, linewidth=1.4)
        ax.text(max(hi, 0) + 0.014, y, f"{m:.2f}".replace("-0.00", "0.00"), va="center", fontsize=12, fontweight="bold")
        ax.text(-0.014, y, name, va="center", ha="right", fontsize=11.5)
    ax.axvline(0, color=GREY, linewidth=1)
    ax.set_xlim(0, 0.42)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks([])
    ax.set_yticks([])
    style(ax)
    fig.text(0.56, 0.69 + 26 / 72 / 5.6, "Average by rule", fontsize=12.5, fontweight="bold", va="baseline")
    fig.text(0.56, 0.69 + 0.045 * 0.60, "Black lines: 95% intervals", fontsize=10.5, color=MUTED, va="center")
    save(fig, "results.png")


def latency(d, t):
    ms = [10, 50, 100, 200, 500, 1000]
    fig = plt.figure(figsize=(11, 4.8))
    heading(fig, "The slower the order, the less it saves",
            f"Dynamic-programming saving per order in ticks, by assumed latency. {t['n_days']} test days, 10 s limit.")
    ax = fig.add_axes([0.06, 0.10, 0.78, 0.66])
    s = [t["latency"][str(m)]["dp"]["tick"] for m in ms]
    for sym in MAIN:
        y = [series(d, f"S0|L{m}|BASE", "dp", "both", contracts=(sym,)).mean() for m in ms]
        ax.plot(ms, y, color=GREY, linewidth=1.5)
        up = sym == "DOGEUSDT"
        ax.annotate(sym[:-4], (22, y[0] + (y[1] - y[0]) * 0.49), xytext=(0, 8 if up else -9), ha="center",
                    textcoords="offset points", va="bottom" if up else "top", fontsize=11, color=MUTED)
    ax.fill_between(ms, [v["boot20_ci95"][0] for v in s], [v["boot20_ci95"][1] for v in s], color=PALE, linewidth=0,
                    zorder=0)
    y = [v["mean"] for v in s]
    ax.plot(ms, y, "-o", color=BLUE, linewidth=3, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    for a, b in zip(ms, y):
        if a in (10, 100, 1000):
            ax.annotate(f"{b:.2f}", (a, b), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=13, fontweight="bold", color=INK)
    ax.text(1180, y[-1], "Average of three\n(band: 95% interval)", va="center", fontsize=11, color=INK, linespacing=1.4)
    ax.set_xscale("log")
    ax.set_xlim(8.4, 1080)
    ax.set_xticks(ms, ["10 ms", "50 ms", "100 ms", "200 ms", "500 ms", "1 s"])
    ax.minorticks_off()
    ax.set_ylim(0, 0.62)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    style(ax, "y")
    save(fig, "latency.png")


def how_it_works():
    fig = plt.figure(figsize=(11, 4.5))
    heading(fig, "How one order is replayed", "Schematic, not data. The rule is fitted on the previous day only.")
    ax = fig.add_axes([0.03, 0.03, 0.94, 0.76])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def box(x, w, title, text, blue=False):
        ax.add_patch(FancyBboxPatch((x, 24), w, 8, boxstyle="round,pad=0,rounding_size=0.8", linewidth=0,
                                    facecolor=PALE if blue else "#f2f4f6"))
        ax.text(x + 1.8, 29.6, title, fontsize=12.5, fontweight="bold", va="center")
        ax.text(x + 1.8, 26.4, text, fontsize=11, color=MUTED, va="center")

    def arrow(x0, y0, x1, y1, c=MUTED):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "color": c, "linewidth": 1.6,
                                                       "shrinkA": 0, "shrinkB": 0, "mutation_scale": 14})

    box(0, 28, "Day 1: fit the rule", "Learn when waiting pays off", True)
    box(36, 28, "Day 2: replay orders", "Only quotes already published")
    box(72, 28, "Compare", "Same order, sent immediately")
    arrow(29, 28, 35, 28)
    arrow(65, 28, 71, 28)

    y, start, send, end = 9, 4, 60, 96
    ax.plot([start, end], [y, y], color=GREY, linewidth=2, solid_capstyle="round")
    for k in range(int((end - start) / 4) + 1):
        ax.plot([start + 4 * k] * 2, [y - 0.7, y + 0.7], color=GREY, linewidth=1.2)
    ax.plot([start, send], [y, y], color=BLUE, linewidth=4, solid_capstyle="round")
    ax.plot([send + 4], [y], "o", color=INK, markersize=12)
    ax.plot([start, send], [y, y], "o", color=BLUE, markersize=12, linestyle="none", markeredgecolor="white",
            markeredgewidth=1.5)
    ax.text(start - 1, y + 5.8, "Order arrives", fontsize=12, fontweight="bold")
    ax.text(start - 1, y + 3.0, "Up to 10 s to trade", fontsize=11, color=MUTED)
    ax.text(32, y + 3.0, "Every 100 ms: send or wait?", fontsize=11.5, color=BLUE, ha="center")
    ax.text(send, y + 5.8, "Send", fontsize=12, fontweight="bold", ha="right")
    ax.text(send, y + 3.0, "The book looks right", fontsize=11, color=MUTED, ha="right")
    ax.text(send + 4, y - 4.2, "Fill, 100 ms later", fontsize=12, fontweight="bold")
    ax.text(send + 4, y - 7.0, "At the best opposite quote", fontsize=11, color=MUTED)
    ax.text(end, y + 5.8, "Time limit", fontsize=12, fontweight="bold", ha="right")
    ax.text(end, y + 3.0, "Send if still waiting", fontsize=11, color=MUTED, ha="right")
    save(fig, "how_it_works.png")


def main():
    out = ROOT / "outputs" / "exploratory"
    t = json.loads((out / "tables.json").read_text())
    d, _, _ = load(out)
    (ROOT / "figures").mkdir(exist_ok=True)
    results(d, t)
    latency(d, t)
    how_it_works()


if __name__ == "__main__":
    main()
