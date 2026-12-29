"""Rebuild Figures 2, 5, 7, and 14 from archived analysis results only.

    python3 redraw_figures.py study/results output

Requires Python 3.10+, matplotlib 3.7+, pandas 1.5+ and numpy 1.23+.
No raw traces, trained models, or network access are required. CSVs are read
directly and never modified. All output is vector PDF with embedded text.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

INK, SOFT, GRID = "#191919", "#52575c", "#e0e3e7"
BLUE, ORANGE, AQUA, PLUM, BROWN, VIOLET = "#176ac3", "#ca5317", "#008d76", "#9b2d6f", "#8a4b12", "#6141c6"
W = 5.16  # approximately the width of the text area when printed in the article
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6, "text.color": INK,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .45,
    "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": .55, "ytick.major.width": .55, "xtick.major.pad": 2,
    "ytick.major.pad": 2, "pdf.fonttype": 42, "hatch.linewidth": .65,
    "axes.titlesize": 8.2, "axes.titleweight": "bold", "axes.titlepad": 4,
    "mathtext.fontset": "dejavusans",
})


def save(fig, dest, name):
    fig.savefig(dest / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def failure(src, dest):
    """The selected job, with a point at the first post-loss score, not an inferred alert."""
    c = pd.read_csv(src / "clock/typical_failure.csv").iloc[0]
    p = pd.read_csv(src / "clock/typical_failure_power.csv").sort_values("minutes")
    s = pd.read_csv(src / "clock/typical_failure_scores.csv").sort_values("minutes")
    end, label = c.end_minutes, c.label_minutes
    first = s[s.minutes > 0].iloc[0]
    assert np.isclose(label - first.minutes, 15) and 0 < first.minutes < end < label
    fig, (a, b, d) = plt.subplots(3, 1, figsize=(W, 3.06), sharex=True,
                                gridspec_kw=dict(height_ratios=(1.05, 1, 1)))
    fig.subplots_adjust(left=.147, right=.987, top=.926, bottom=.144, hspace=.16)
    x0, x1 = -62, 33
    for y, text, lag in ((2, "Heartbeat present", 0), (1, "Job recorded as running", end),
                         (0, "Node labelled healthy", label)):
        a.barh(y, -x0, left=x0, height=.68, color=BLUE, lw=0)
        a.text(x0 + 1.4, y, text, va="center", color="white", fontsize=7.3)
        if lag > 0:
            a.barh(y, lag, left=0, height=.68, color="white", edgecolor=BLUE, hatch="////", lw=.65)
            a.text(lag + 1.1, y, f"+{lag:.1f} min", va="center", fontsize=7.3,
                   bbox=dict(facecolor="white", edgecolor="none", pad=.35))
    a.set_ylim(-.55, 2.55)
    a.set_yticks([2, 1, 0], ["Heartbeat", "Job table", "Monitoring"], color=INK)
    a.tick_params(axis="both", length=0, pad=4)
    a.grid(False)
    a.spines[["left", "bottom"]].set_visible(False)
    for x, text in ((-1.35, "Loss $S$"), (end, "End $E$"), (label + .6, "Label $L$")):
        a.text(x, 2.70, text, ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    p = p[p.minutes.between(x0, x1)]
    b.plot(p.minutes, p.watt, color=INK, lw=.72)
    b.text(3, 1100, "No further readings", va="center", fontsize=7.2,
           bbox=dict(facecolor="white", edgecolor="none", pad=.45))
    b.set_ylabel("Power (W)")
    b.set_ylim(400, 1850)
    b.set_yticks([500, 1000, 1500])
    s = s[s.minutes.between(x0, x1)]
    # Points are 15 min apart. Avoid interpolating the score across node loss.
    for _, subset in s.groupby(s.minutes > 0):
        d.plot(subset.minutes, subset.sensors_mean, color=VIOLET, marker="o", ms=4.2,
               mec="white", mew=.6, lw=1.35, zorder=3)
    d.plot(first.minutes, first.sensors_mean, "o", ms=7.5, mfc="none", mec=INK, mew=.9,
           clip_on=False, zorder=4)
    d.annotate(f"{first.sensors_mean:.2%} at +{first.minutes:.1f} min",
               xy=(first.minutes, first.sensors_mean), xytext=(14, .69),
               fontsize=7.4, ha="center", va="center",
               bbox=dict(facecolor="white", edgecolor="none", pad=.8),
               arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkB=5), zorder=5)
    d.set_ylabel("Sensor score\n(percentile)")
    d.set_ylim(.52, 1.08)
    d.set_yticks([.6, .8, 1])
    d.yaxis.set_major_formatter(PercentFormatter(1, 0))
    d.set_xlabel("Minutes relative to the last heartbeat")
    d.set_xlim(x0, x1)
    d.set_xticks(range(-60, 31, 10))
    for ax in (a, b, d):
        for x in (0, end, label):
            ax.axvline(x, color=INK if x == 0 else SOFT, lw=.87 if x == 0 else .65,
                       ls="-" if x == 0 else (0, (3, 2)), zorder=0 if ax is a else 1.6)
    fig.align_ylabels((b, d))
    print(f"Fig. 2  First post-loss sample {first.minutes:+.4f} min, percentile {first.sensors_mean:.2%}, "
          f"end {end:+.4f} min, label {label:+.4f} min.")
    save(fig, dest, "fig_one_failure")


def clock_error(src, dest):
    """Each upper point is the maximum across six notification budgets."""
    shifts = (0, 3, 6, 9, 12, 14, 15, 16, 18, 21, 24, 27, 30)
    guards = (("No guard", ""), ("15 min guard", "G15_"), ("30 min guard", "G30_"))
    fig, grid = plt.subplots(2, 2, figsize=(W, 2.81), sharex=True,
                            gridspec_kw=dict(height_ratios=(2.36, 1)))
    fig.subplots_adjust(left=.151, right=.99, top=.916, bottom=.254, wspace=.19, hspace=.16)
    for j, (system, col) in enumerate((("Mira", ORANGE), ("Theta", AQUA))):
        ax, strip = grid[0, j], grid[1, j]
        for row, (name, tag) in enumerate(guards):
            counts, maxima = [], []
            for x in shifts:
                d = pd.read_csv(src / f"shift/{system.lower()}_{tag}S{x}_choice.csv")
                d = d[d.standard == "tests 1 and 2"]
                assert len(d) == d.budget.nunique() == 6
                counts.append(int((d.pick != "none").sum()))
                maxima.append(int(d.later.max()))
            if row == 0:
                ax.plot(shifts, maxima, color=col, marker="o", ms=3.5, mec="white",
                        mew=.55, lw=1.55, clip_on=False, zorder=3)
                ax.set_ylim(0, max(maxima)*1.19)
                ax.text(30.1, max(maxima)*.87, f"{max(maxima)} counted\n0 protected",
                        ha="right", va="top", fontsize=7.2, linespacing=1.18)
                print(f"Fig. 5  {system} maximum apparent count by shift, no guard: {dict(zip(shifts, maxima))}")
            for x, n in zip(shifts, counts):
                strip.plot(x, -row, "o", ms=3.5, mfc=col if n else "white", mec=col if n else SOFT, mew=.75)
        for a in (ax, strip):
            a.axvline(15, color=SOFT, lw=.77, ls=(0, (3, 2)), zorder=1.5)
            a.set_xlim(-1, 31)
        ax.set_title(system, loc="left")
        ax.text(.466, .963, "15 min lead", transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=SOFT)
        strip.set_ylim(-2.6, .6)
        strip.set_yticks([0, -1, -2], [v[0] for v in guards] if j == 0 else [""]*3, color=INK)
        strip.grid(axis="y", visible=False)
        strip.tick_params(axis="y", length=0, pad=3)
        strip.set_xticks([0, 5, 10, 15, 20, 25, 30])
    grid[0, 0].set_ylabel("Maximum incidents\ncounted as protected")
    fig.text(.56, .124, "Delay added to the loss time (min)", ha="center", va="center")
    handles = [Line2D([], [], ls="", marker="o", ms=4.1, mfc=c, mec=INK, mew=.75) for c in (INK, "white")]
    fig.legend(handles, ["Rule selected at one or more budgets", "No rule selected"],
               loc="lower center", ncol=2, frameon=False, fontsize=7.4,
               handlelength=1.1, handletextpad=.4, columnspacing=2.2, borderaxespad=.12)
    save(fig, dest, "fig_clock_error")


def effective(src, dest):
    """Top row shows incident-resampling intervals. Bottom row shows point estimates."""
    d = pd.read_csv(src / "effective/w1_effective_lead.csv")
    d = d[d.lead <= 120]
    style = {"S": ("-", "Node loss ($S$)"), "E": ((0, (4.5, 1.7)), "Job end ($E$)"),
             "L": ((0, (1, 1.4)), "Label change ($L$)")}
    fig, grid = plt.subplots(2, 3, figsize=(W, 3.05), sharex=True, sharey=True)
    fig.subplots_adjust(left=.134, right=.972, top=.825, bottom=.141, wspace=.148, hspace=.157)
    for col, (key, title, color) in enumerate((("m100", "Marconi100", BLUE),
                                              ("mira", "Mira", ORANGE), ("theta", "Theta", AQUA))):
        for row, value in enumerate(("reached", "kept")):
            ax = grid[row, col]
            ax.axvline(15, color=SOFT, lw=.68, ls=(0, (3, 2)), zorder=1.6)
            for clock, (ls, _) in style.items():
                g = d[(d.system == key) & (d.clock == clock)].sort_values("lead")
                if g.empty:
                    continue
                if row == 0:
                    ax.fill_between(g.lead.to_numpy(), g.lo.to_numpy(), g.hi.to_numpy(), color=color,
                                    alpha=.13, lw=0)
                ax.plot(g.lead, g[value], color=color, ls=ls, lw=1.42, clip_on=True)
                if col == row == 0 and clock in ("S", "L"):
                    v = g.loc[g.lead == 15, value].item()
                    assert round(100*v) == {"S": 60, "L": 14}[clock]
                    print(f"Fig. 7  Marconi100, {clock}, 15 min: {v:.6f}")
                    ax.plot(15, v, marker="o", ms=4.1, color=INK, mec="white", mew=.6, zorder=6)
                    xytext = (68, .864) if clock == "S" else (68, .16)
                    ax.annotate(f"{v:.0%} ({clock})", (15, v), xytext, ha="center", va="center",
                                fontsize=7.6, fontweight="bold", zorder=5,
                                bbox=dict(facecolor="white", edgecolor="none", pad=.6),
                                arrowprops=dict(arrowstyle="-", lw=.7, color=INK, shrinkB=3))
            ax.set_xlim(0, 120)
            ax.set_ylim(0, 1.008)
            ax.set_xticks([0, 15, 30, 60, 90, 120])
            ax.set_yticks([0, .25, .5, .75, 1])
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.tick_params(axis="x", labelsize=7.1, pad=2)
        grid[0, col].set_title(title, loc="left")
    grid[0, 0].set_ylabel("Mean job share\nreached in time")
    grid[1, 0].set_ylabel("Lost node-hours\npreserved")
    fig.text(.559, .038, "Nominal lead time (min)", ha="center", va="center")
    fig.legend([Line2D([], [], color=INK, ls=v[0], lw=1.4) for v in style.values()],
               [v[1] for v in style.values()], loc="upper center", ncol=3, frameon=False,
               fontsize=7.7, handlelength=2.8, columnspacing=2.4, borderaxespad=.16)
    save(fig, dest, "fig_effective")


def robustness(src, dest):
    """All settings shown in the original figure, in the same order. Empty cells are untested."""
    d = pd.read_csv(src / "robust/summary.csv")
    d = d[d.standard == "tests 1 and 2"].set_index(["setting", "system"])
    assert d.index.is_unique
    groups = [
        ("Warning window", [("late5", "5–90 min"), ("late30", "30–90 min"), ("early60", "15–60 min"),
                            ("early180", "15 min–3 h"), ("early1440", "15 min–24 h")]),
        ("Merge interval", [("gap10", "Loss 10 min"), ("gap60", "Loss 60 min"), ("gap180", "Loss 3 h"),
                            ("merge30", "Alert 30 min"), ("merge120", "Alert 2 h")]),
        ("Checkpoints", [("phi10", "10% memory"), ("phi100", "100% memory"), ("never", "No schedule"),
                         ("half", "Half interval"), ("double", "Twice interval"), ("guard15", "15 min guard")]),
        ("Loss definition", [("Sminus5", "5 min early"), ("Splus5", "5 min late"), ("Splus15", "15 min late"),
                             ("ended15", "Short delay"), ("lostnode", "Any dead node"), ("task", "Task only")])]
    systems = [("m100", "Marconi100", BLUE, "o"), ("stampede", "Stampede", PLUM, "s"),
               ("mira", "Mira", ORANGE, "^"), ("theta", "Theta", AQUA, "D"), ("intrepid", "Intrepid", BROWN, "v")]
    fig = plt.figure(figsize=(W, 1.68))
    Wp, Hp = fig.get_size_inches() * 72
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, Wp), ylim=(0, Hp))
    ax.axis("off")
    left = [1, 90, 178, 273, Wp-1]
    selected = []
    for k, (title, rows) in enumerate(groups):
        lo, hi = left[k], left[k+1]
        ax.text((lo+hi)/2, Hp-7, title, va="center", ha="center", fontsize=7.6, fontweight="bold")
        ax.plot([lo+2, hi-2], [Hp-14]*2, lw=.65, color=SOFT)
        for row, (key, label) in enumerate(rows):
            y = Hp - 22 - row*12.2
            first_x = hi - 36
            ax.text(first_x-6, y, label, va="center", ha="right", fontsize=7.1)
            for j, (s, name, color, marker) in enumerate(systems):
                if (key, s) not in d.index:
                    continue
                n = int(d.loc[(key, s), "deployed"])
                if n:
                    selected.append((key, name, n))
                ax.plot(first_x+j*7.2, y, marker=marker, ms=4.3 if marker != "D" else 3.95,
                        mfc=color if n else "white", mec=color, mew=.92, ls="")
    print("Fig. 14  Settings with a selected rule:", selected)
    handles = [Line2D([], [], ls="", marker=m, ms=4.5, mfc="white", mec=c, mew=.92)
               for _, _, c, m in systems]
    fig.legend(handles, [v[1] for v in systems], loc="lower center", bbox_to_anchor=(.5, .082),
               ncol=5, frameon=False, fontsize=7.5, handlelength=1.05, handletextpad=.36,
               columnspacing=1.7, borderaxespad=0)
    ax.text(Wp/2, 6.5, "Filled symbols indicate selection at one or more budgets.",
            ha="center", va="center", fontsize=7.3, color=SOFT)
    save(fig, dest, "fig_robust")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Unpacked 5_code_results_logs/results directory")
    parser.add_argument("output", type=Path, help="Directory for the four PDF figures")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for plot in (failure, clock_error, effective, robustness):
        plot(args.results, args.output)

