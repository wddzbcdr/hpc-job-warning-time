"""Rebuild Figures 3, 4 and 9–13 from archived study inputs.

    python3 -I redraw_remaining.py study/results output [study/data/tables]

Based on the study's paper/figures.py. Requires NumPy, pandas, pyarrow
and Matplotlib 3.7+. Figure 4 also uses the archived mira_losses.parquet
and theta_losses.parquet files in the tables directory.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, OUT = map(Path, sys.argv[1:3])
TABLES = Path(sys.argv[3]) if len(sys.argv) > 3 else RES.resolve().parent / "data/tables"
OUT.mkdir(exist_ok=True)
INK, SOFT, GRID = "#191919", "#52575c", "#e0e3e7"
BLUE, ORANGE, AQUA, PLUM, BROWN, VIOLET = "#176ac3", "#ca5317", "#008d76", "#9b2d6f", "#8a4b12", "#6141c6"
W = 5.16  # approximately the width of the text area when printed in the article
RED = "#c5323d"
COLOR = {"Marconi100": BLUE, "Mira": ORANGE, "Theta": AQUA, "Stampede": PLUM, "Intrepid": BROWN}
MARK = {"Marconi100": "o", "Stampede": "s", "Mira": "^", "Theta": "D"}                                                   # for print without colour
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


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def per_incident(minutes, inc):
    return pd.Series(minutes).groupby(np.asarray(inc)).median().dropna().values


def incidents(t, gap=30):
    t = np.asarray(t, float)
    o = np.argsort(t, kind="stable")
    k = np.empty(len(t), int)
    k[o] = np.r_[0, np.cumsum(np.diff(t[o]) > gap * 60)]
    return k


def two_tests():
    """Both tests on one real rule of Mira (message 00080013, 30 times within 60 minutes)."""
    from math import exp, factorial
    r = pd.read_csv(RES / "final4/mira_rules.csv").set_index("name").loc["00080013 c=30"]
    q = pd.read_csv(RES / "final4/mira_choice.csv")
    later = q[(q.standard == "jobs") & (q.budget == 1)].iloc[0]
    K = 165
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.22), width_ratios=(1, 1.03))
    tail = lambda k: 1 - sum(exp(-r.expected) * r.expected ** i / factorial(i) for i in range(k))
    ks = np.arange(1, 10)
    a.axhspan(1e-7, .05 / K, color="#e8f3ea", lw=0)
    a.plot(ks, [tail(k) for k in ks], color=SOFT, marker="o", ms=4, lw=1)
    a.plot(r.hits, r.p, "o", ms=8, color=ORANGE, mec="white")
    a.axhline(.05 / K, color=INK, lw=.9)
    a.set_yscale("log")
    a.set_ylim(1e-6, 1.5)
    a.set_xlim(.6, 9.3)
    a.set_xticks(ks)
    a.minorticks_off()
    a.set_yticks([1e-6, 1e-4, .01, 1], ["1e−6", "1e−4", "0.01", "1"])
    a.text(.9, .05 / K * .60, f"Limit 0.05/{K}", fontsize=7.3, va="top")
    a.text(.9, 2.1e-6, "Pass", fontsize=7.3, color=INK)
    a.annotate(f"{int(r.hits)} hits\n$p={r.p:.4f}$", (r.hits + .1, r.p * 1.25), (7.65, .24),
               fontsize=7.4, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.7))
    a.set_xlabel("Incidents warned in time, $k$")
    a.set_ylabel("Probability of at least $k$ hits\nunder random placement")
    a.set_title("Test 1. Better than chance?", loc="left")
    u = 1000
    ys = [3.1, 2.1, .7, -.3]
    b.barh(ys, [r.saved / u, r.spent / u, later.saved / u, later.spent / u], height=.62, color=[ORANGE, "#f9c3a4", ORANGE, "#f9c3a4"], lw=0)
    b.plot([r.saved_low / u, r.saved_high / u], [ys[0]] * 2, color=INK, lw=1)
    b.plot(r.saved_low / u, ys[0], marker="|", ms=9, color=INK, mew=1.8)
    b.text(r.saved_low / u + 8, ys[0] + .42, f"Lower bound {r.saved_low / u:,.0f}", fontsize=7.5, va="bottom")
    b.text(r.spent / u + 8, ys[1], f"{r.spent / u:,.0f}", fontsize=7.5, va="center")
    b.text(8, ys[2], f"{later.saved / u:,.0f}", fontsize=7.5, va="center")
    b.text(later.spent / u + 8, ys[3], f"{later.spent / u:,.0f}", fontsize=7.5, va="center")
    b.set_yticks(ys, ["Saved", "Spent", "Saved", "Spent"], color=INK)
    b.tick_params(axis="y", length=0)
    b.set_ylim(-.85, 4.25)
    b.set_xlim(0, 640)
    b.grid(axis="y", visible=False)
    b.axhline(1.4, color=GRID, lw=.8)
    b.text(632, 1.60, "Selection period", fontsize=7.5, color=SOFT, ha="right", va="bottom")
    b.text(632, -.62, "Later period", fontsize=7.5, color=SOFT, ha="right", va="bottom")
    b.set_xlabel("Thousand node-hours")
    b.set_title("Test 2. Worth the cost?", loc="left")
    fig.subplots_adjust(left=.135, right=.982, bottom=.20, top=.885, wspace=.32)
    print("two tests:", r.hits, r.expected, r.p, .05 / K, "first k that passes", next(k for k in range(1, 20) if tail(k) < .05 / K), r.saved, r.saved_low, r.saved_high, r.spent, later.spent)
    save(fig, "fig_two_tests")


def stampede_late():
    """Share of incidents on Stampede recorded 15 minutes or more after the loss, with its interval (j2_deconv.py)."""
    import re
    one, two = open(RES / "stampede/j2_deconv.txt").read().split("\n")[:2]
    v = re.search(r"\b15: np\.float64\(([\d.]+)\)", one)
    w = re.search(r"\b15: \(np\.float64\(([\d.]+)\), np\.float64\(([\d.]+)\)\)", two)
    return [float(v[1]), float(w[1]), float(w[2])]


def clocks():
    b = pd.read_parquet(RES / "clock/s3_base.parquet")
    b = b[b.cause == "silent node"]
    m, t = (pd.read_parquet(TABLES / f"{s}_losses.parquet").sort_values("S").drop_duplicates(["a", "E", "nodes"]) for s in ("mira", "theta"))
    c = pd.read_csv(RES / "cray/h4_failures.csv")
    lag = c[(c.how == "panic") & (c.day >= "01-04")].lag.values / 60
    e, l = per_incident((b.e - b.S) / 60, b.inc), per_incident(b.labl + (b.e - b.S) / 60, b.inc)     # labl: minutes after the end of the job
    curves = [("Cray XC30, message", lag, INK, "-"),
              ("Mira, end of job", per_incident((m.E - m.S) / 60, incidents(m.S)), ORANGE, (0, (1.6, 1.1))),
              ("Theta, end of job", per_incident((t.E - t.S) / 60, incidents(t.S)), AQUA, (0, (5, 1.3, 1.4, 1.3))),
              ("Marconi100, end of job", e, BLUE, "-"),
              ("Marconi100, label", l, BLUE, (0, (4, 1.5)))]
    fig = plt.figure(figsize=(W, 2.94))
    ax = fig.add_axes((.116, .27, .39, .64))
    bx = fig.add_axes((.748, .27, .219, .64))
    for name, v, col, ls in curves:
        v = np.sort(np.maximum(v, .01))
        ax.step(np.r_[.01, v, 2000], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", color=col, ls=ls, lw=1.45, label=name)
        if np.median(v) > .01:
            ax.plot(np.median(v), .5, "o", ms=5, color=col, mec="white", mew=.8, zorder=5)
        print(name.replace("\n", " "), "n", len(v), "median", round(np.median(v), 2))
    ax.set_xscale("log")
    ax.set_xlim(.015, 1500)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([1 / 60, 1 / 6, 1, 15, 600], ["1 s", "10 s", "1 min", "15 min", "10 h"])
    ax.minorticks_off()
    ax.set_xlabel("Delay from loss to record")
    ax.set_ylabel("Share of incidents")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_title("Cumulative distribution", loc="left")
    r = pd.read_csv(RES / "clock/r3_all_systems.csv")[["record", "incidents", "median", "ge15", "_loge15", "_hige15"]]
    r.loc[len(r)] = ["Stampede, end of job", 211, 0.0] + stampede_late()
    r = r.sort_values(["ge15", "median"], ascending=[False, False]).reset_index(drop=True)
    y = -np.arange(len(r))
    col = [next((k for s, k in COLOR.items() if n.startswith(s)), SOFT) for n in r.record]
    bx.hlines(y, r._loge15, r._hige15, color=col, lw=2, alpha=.45)
    bx.scatter(r.ge15, y, s=34, c=col, edgecolors="white", linewidths=.9, zorder=4)
    short = lambda n: n.replace("terminal message", "message").replace("end of job attempt", "end of job").replace("monitoring label", "label")
    bx.set_yticks(y, [short(n) for n in r.record], color=INK, fontsize=7.2)
    bx.tick_params(axis="y", length=0)
    bx.spines["left"].set_visible(False)
    bx.grid(axis="y", visible=False)
    bx.set_xlim(-.045, 1)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    bx.set_xticks([0, .5, 1])
    bx.set_xlabel("Share of incidents")
    fig.text(.746, .927, "Recorded at least 15 min late", ha="center", va="bottom",
             fontsize=8.2, weight="bold")
    handles, labels = ax.get_legend_handles_labels()
    order = [0, 3, 1, 4, 2]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=3, frameon=False, fontsize=7.2, columnspacing=1.8, handletextpad=.5, borderaxespad=0)
    save(fig, "fig_clocks")


def which_or_when():
    """Left: score of the failing unit against other busy units, by hours before the loss. Right: how much more the score rises than in healthy jobs of the same age."""
    fig = plt.figure(figsize=(W, 2.83))
    left = fig.add_gridspec(1, 3, left=.125, right=.646, bottom=.28, top=.906, wspace=.115)
    right = fig.add_gridspec(1, 1, left=.83, right=.974, bottom=.28, top=.906)
    ax = [fig.add_subplot(left[0, i]) for i in range(3)] + [fig.add_subplot(right[0, 0])]
    names = ["12\u201324 h", "6\u201312 h", "3\u20136 h", "1.5\u20133 h", "15\u201390 min", "<15 min"]
    for a, (key, name) in zip(ax, (("stampede", "Stampede"), ("mira", "Mira"), ("theta", "Theta"))):
        d = pd.read_csv(RES / "learned" / f"n7_{key}.csv")
        d = d[(d.period == "later") & (d.subset == "all")].sort_values("from_h", ascending=False)
        x = np.arange(6)
        for who, c, z in (("not lost", SOFT, 2), ("lost", COLOR[name], 3)):
            q = d[d.jobs == who]
            a.fill_between(x, q.lo, q.hi, color=c, alpha=.15, lw=0, zorder=z)
            a.plot(x, q.value, color=c, lw=1.4 if who == "not lost" else 2, marker="s" if who == "not lost" else "o", ms=3.3, zorder=z + 2)
        a.axhline(.5, color=SOFT, lw=.7, ls=(0, (3, 3)), zorder=1)
        a.axvspan(3.5, 4.5, color=GRID, alpha=.6, lw=0, zorder=0)
        a.set_xticks(x, names, rotation=65, ha="right", rotation_mode="anchor", fontsize=7.2)
        a.set_ylim(.3, .9)
        a.set_title(name, loc="left")
        a.grid(axis="x", visible=False)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        if a is not ax[0]:
            a.set_yticklabels([])
    ax[0].set_ylabel("Other busy units\nwith a lower score")
    ax[1].set_xlabel("Time before node loss")
    ax[0].text(2.5, .85, "Lost jobs", fontsize=7.2, ha="center")
    ax[0].text(2.5, .455, "Matched jobs", fontsize=7.2, ha="center", va="top")
    e, b = pd.read_csv(RES / "learned/n4_excess.csv"), ax[3]
    e = e[(e.period == "later") & e.run.isin(["stampede", "mira", "theta"])]
    order = [(r, m) for r in ("stampede", "mira", "theta") for m in ("both", "job", "usage" if r == "stampede" else "hw")]
    label, y, ys = dict(both="both", job="job", usage="node use", hw="hardware"), 0, []
    for i, (r, m) in enumerate(order):
        y -= 1 + (.7 if i % 3 == 0 and i else 0)
        q = e[(e.run == r) & (e.model == m)].iloc[0]
        c = COLOR[r.capitalize()]
        b.plot([q.excess_lo, q.excess_hi], [y, y], color=c, lw=2, alpha=.45)
        b.plot(q.excess, y, "o", color=c, ms=5.5, mec="white", mew=.8)
        ys.append(y)
    b.axvline(0, color=INK, lw=.8)
    b.set_yticks(ys, [("" if i % 3 else r.capitalize() + ", ") + label[m] for i, (r, m) in enumerate(order)], color=INK, fontsize=7.2)
    b.tick_params(axis="y", length=0, pad=1)
    b.set_xlim(-.2, .2)
    b.set_ylim(ys[-1] - .7, ys[0] + .8)
    b.set_xticks([-.1, 0, .1], ["\u22120.1", "0", "0.1"])
    b.spines["left"].set_visible(False)
    b.grid(axis="y", visible=False)
    b.set_title("Rise before loss", loc="right")
    fig.text(.836, .167, "Difference in AUROC\n(lost jobs minus\nmatched jobs)", ha="center", va="top")
    save(fig, "fig_who")


def deployed():
    """What each standard deploys and what this does later: share of choices with a predictor, incidents warned in time, net node-hours, beside the same warnings on random units."""
    d = pd.read_csv(RES / "selection/by_budget.csv")
    stds, tick = ["events", "jobs", "test 1", "tests 1 and 2"], ["events", "jobs", "test 1", "both tests"]
    fig, axs = plt.subplots(3, 4, figsize=(W, 4.22), sharex=True, height_ratios=(1, 1.05, 1.2))
    for c, (key, name) in enumerate((("m100", "Marconi100"), ("stampede", "Stampede"), ("mira", "Mira"), ("theta", "Theta"))):
        g, col = d[d.system == key], COLOR[name]
        for i, s in enumerate(stds):
            q = g[g.standard == s]
            if not len(q):
                for r in range(3):
                    axs[r, c].text(i, .5, "n/a", transform=axs[r, c].get_xaxis_transform(), ha="center", va="center", fontsize=7.2, color=SOFT)
                continue
            n, of = q.deployed.sum(), q.choices.sum()
            axs[0, c].bar(i, n / of, width=.62, color=col, lw=0)
            axs[0, c].text(i, n / of + .04, f"{n}", ha="center", va="bottom", fontsize=7.2)
            q = q[(q.budget == 1) & (q.deployed > 0)]
            if not len(q):
                for r in (1, 2):
                    axs[r, c].plot(i, 0, marker="x", ms=5, color=SOFT, mew=1.1, clip_on=False, zorder=5)
                continue
            off = np.linspace(-.24, .24, len(q)) if len(q) > 1 else [0]
            for o, z in zip(off, q.itertuples()):
                axs[1, c].plot([i + o] * 2, [z.random_hits, z.later], color=col, lw=.8, alpha=.6)
                axs[1, c].plot(i + o, z.random_hits, "o", ms=4.8, mfc="white", mec=col, mew=1.1, zorder=4, clip_on=False)
                axs[1, c].plot(i + o, z.later, "o", ms=4.8, color=col, mec="white", mew=.6, zorder=5, clip_on=False)
                axs[2, c].plot([i + o] * 2, [z.lo95_1w / 1000, z.hi95_1w / 1000], color=col, lw=1.6, alpha=.4)
                axs[2, c].plot(i + o, z.random_net / 1000, "o", ms=4.8, mfc="white", mec=col, mew=1.1, zorder=4)
                axs[2, c].plot(i + o, z.net / 1000, "o", ms=4.8, color=col, mec="white", mew=.6, zorder=5)
        choices = int(g[g.standard == "jobs"].choices.sum())
        axs[0, c].set_title(f"{name}\n({choices} choices)", loc="center", fontsize=7.8)
        axs[0, c].set_ylim(0, 1.22)
        axs[0, c].set_yticks([0, .5, 1])
        axs[0, c].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        axs[1, c].set_ylim(-.25, 3.4)
        axs[1, c].set_yticks([0, 1, 2, 3])
        axs[2, c].axhline(0, color=INK, lw=.8)
        axs[2, c].set_xticks(range(4), tick, fontsize=7.2, rotation=55, ha="right", rotation_mode="anchor", color=INK)
        axs[2, c].set_xlim(-.55, 3.55)
        for r in range(3):
            axs[r, c].grid(axis="x", visible=False)
            axs[r, c].tick_params(axis="x", length=0)
            if c and r < 2:
                axs[r, c].set_yticklabels([])
    axs[0, 0].set_ylabel("Choices with\na predictor")
    axs[1, 0].set_ylabel("Later incidents\nwarned in time")
    axs[2, 0].set_ylabel("Net saving later\n(1,000 node-hours)")
    fig.align_ylabels(axs[:, 0])
    H = lambda **k: plt.Line2D([], [], ls="", **k)
    fig.legend([H(marker="o", ms=5, color=INK, mec="white"), H(marker="o", ms=5, mfc="white", mec=INK), H(marker="x", ms=5, color=SOFT)],
               ["Deployed (one point per seed)", "Random placement", "No deployment"], loc="lower center", ncol=3, frameon=False, fontsize=7.5, handletextpad=.2, columnspacing=1.8, borderaxespad=0)
    fig.subplots_adjust(left=.13, right=.985, top=.906, bottom=.184, wspace=.44, hspace=.27)
    save(fig, "fig_deployed")


def control():
    """Predictors of known value on Marconi100: which one does each standard select? Second row: the false warnings are those of a real predictor."""
    kinds = [("useful", BLUE, "useful predictor"), ("real model", "#a9cbf5", "a real predictor"), ("none", "#dedede", "nothing"), ("useless", RED, "useless predictor")]
    rows = [("single false\nwarnings at random", "m100_partner_seed*.csv"), ("false warnings of\nreal predictors", "m100_false*_seed*.csv")]
    rows = [(n, sorted((RES / "control").glob(x))) for n, x in rows]
    rows = [(n, pd.concat([pd.read_csv(f) for f in fs])) for n, fs in rows if fs]
    fig, grid = plt.subplots(len(rows), 4, figsize=(W, 1.0 + 1.2 * len(rows)), sharey=True, sharex=True, squeeze=False)
    for axs, (row, d) in zip(grid, rows):
        for ax, (s, name) in zip(axs, (("events", "Events"), ("jobs", "Jobs"), ("test 1", "Test 1"), ("tests 1 and 2", "Both tests"))):
            t = d[d.standard == s].groupby("recall").pick.value_counts(normalize=True).unstack(fill_value=0)
            base = np.zeros(len(t))
            for k, col, _ in kinds:
                v = t[k].values if k in t else np.zeros(len(t))
                ax.bar(range(len(t)), v, bottom=base, width=.90, color=col, edgecolor="white", lw=.55, hatch="///" if k == "useless" else None)
                for i, (a, h) in enumerate(zip(base, v)):
                    if h >= .11 and k in ("useful", "useless"):
                        ax.text(i, a + h / 2, f"{int(h * 100 + .5 + 1e-9)}", ha="center", va="center", fontsize=7.2, color="white", bbox=dict(facecolor=RED, edgecolor="none", pad=.8) if k == "useless" else None)
                    elif h > 0 and k == "useful":                            # a low bar: the number stands above it
                        ax.text(i, a + h + .02, f"{int(h * 100 + .5 + 1e-9)}", ha="center", va="bottom", fontsize=7.2, color=INK)
                base += v
            ax.set_xticks(range(len(t)), [f"{r:g}" for r in t.index])
            if row == rows[0][0]:
                ax.set_title(name, loc="left")
            ax.set_ylim(0, 1)
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="x", length=0)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
            print("control", row.replace("\n", " "), s, t.round(3).to_dict())
        axs[0].set_ylabel("Share of choices", fontsize=8)
        axs[3].text(1.04, .5, row, transform=axs[3].transAxes, rotation=270, va="center", ha="left", fontsize=7.5, linespacing=1.15)
    h = fig.get_figheight()
    fig.text(.51, .27 / h, "Recall of the two predictors with planted warnings", fontsize=8, ha="center", va="bottom")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=c, ec="white", lw=0, hatch="/////" if k == "useless" else None) for k, c, _ in kinds], [n for *_, n in kinds], loc="lower center", ncol=4, frameon=False, fontsize=7.5, handlelength=1, handleheight=1, columnspacing=1.8, borderaxespad=0)
    fig.subplots_adjust(left=.116, right=.925, top=.93, bottom=.19, wspace=.12, hspace=.15)
    save(fig, "fig_control")


def policies():
    """Cost of failures and precautions, split into checkpoints and lost work."""
    d = pd.read_csv(RES / "policies/v6_policies_0.3_partner.csv")
    rows = [("no checkpoint", "No checkpoints"), ("best single interval", "Best interval"), ("best interval + warnings 0.1 0.5", "+ warnings (0.1 recall)"), ("best interval + warnings 0.4 0.5", "+ warnings (0.4 recall)"),
            ("best interval + perfect warnings", "+ perfect warnings")]
    fig, axs = plt.subplots(1, 5, figsize=(W, 2.04), sharey=True)
    for ax, s in zip(axs, ("Marconi100", "Stampede", "Mira", "Theta", "Intrepid")):
        g = d[d.system == s].set_index("policy")
        for y, (k, _) in enumerate(rows):
            r = g.loc[k]
            ax.barh(-y, r.lost, height=.66, color=COLOR[s], lw=0)
            ax.barh(-y, r.spent, left=r.lost, height=.66, color="white", edgecolor=COLOR[s], hatch="//////", lw=.7)
            ax.text(r.total + g.loc[[k for k, _ in rows]].total.max() * .075, -y, f"{r.total:.2f}", va="center", fontsize=7.2)
        ax.set_xlim(0, g.loc[[k for k, _ in rows]].total.max() * 1.69)
        ax.set_title(s, loc="left", fontsize=7.8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:g}"))
    axs[0].set_yticks(-np.arange(len(rows)), [n for _, n in rows], color=INK, fontsize=7.5)
    fig.text(.62, .14, "Share of node-hours used (%)", fontsize=8, ha="center", va="bottom")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=INK), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//////", lw=.7)], ["work lost", "checkpoints"], loc="lower center", ncol=2, frameon=False, fontsize=7.5, handlelength=1.2, handleheight=1, columnspacing=2.4, borderaxespad=0)
    fig.subplots_adjust(left=.248, right=.988, top=.88, bottom=.33, wspace=.17)
    save(fig, "fig_policies")


def months():
    """Records needed until both tests recognise a good predictor in 80% of the trials."""
    d = pd.read_csv(RES / "policies/v7_months.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.30), sharey=True)
    names = {"marconi100": "Marconi100", "stampede": "Stampede", "mira": "Mira", "theta": "Theta"}
    ps = [.02, .05, .1, .5]
    for ax, r in zip(axs, (.1, .2, .4)):
        for k, n in names.items():
            g = d[(d.system == k) & (d.recall == r)].set_index("precision").both.reindex(ps)
            ax.plot(ps, g.values, color=COLOR[n], marker=MARK[n], ms=5 if MARK[n] == "o" else 4.6, mec="white", mew=.7, lw=1.6, label=n)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ps, ["0.02", "0.05", "0.1", "0.5"])
        ax.set_yticks([3, 6, 12, 24, 60, 120], ["3", "6", "12", "24", "60", "120"])
        ax.minorticks_off()
        ax.set_ylim(1.7, 150)
        ax.set_title(f"Recall {r:g}", loc="left")
    axs[1].set_xlabel("Precision of warnings")
    axs[0].set_ylabel("Months of records")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=2.2, borderaxespad=0)
    fig.subplots_adjust(left=.1, right=.978, top=.895, bottom=.265, wspace=.23)
    save(fig, "fig_months")


if __name__ == "__main__":
    two_tests()
    clocks()
    which_or_when()
    deployed()
    control()
    policies()
    months()
