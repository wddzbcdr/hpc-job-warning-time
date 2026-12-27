"""Figures of the paper, drawn from the files of the package only. usage: python3 -I figures.py RESULTS_DIR OUT_DIR [TABLES_DIR]"""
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
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#257de0 #f47230 #00b894 #f2a600 #ee7fac #008a17 #6a4ce2 #ec4647".split()
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"Marconi100": BLUE, "Mira": ORANGE, "Theta": AQUA, "Cray XC30": YELLOW, "SURF Lisa": VIOLET}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "lines.linewidth": 2, "pdf.fonttype": 42, "axes.axisbelow": True})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def per_incident(minutes, inc):
    return pd.Series(minutes).groupby(np.asarray(inc)).median().dropna().values


def incidents(t, gap=30):
    t = np.asarray(t, float)
    o = np.argsort(t, kind="stable")
    k = np.empty(len(t), int)
    k[o] = np.r_[0, np.cumsum(np.diff(t[o]) > gap * 60)]
    return k


def three_clocks():
    """Schematic with the Marconi100 medians: what a warning 30 minutes before the label leaves to the job."""
    c = pd.read_csv(RES / "clock/r3_all_systems.csv").set_index("record")["median"]
    E, L = float(c["Marconi100, end of job"]), float(c["Marconi100, monitoring label"])
    w = L - 30
    fig, ax = plt.subplots(figsize=(6.3, 2.0))
    ax.barh(0, 27, left=-27, height=.5, color=BLUE, lw=0)
    ax.barh(0, E, left=0, height=.5, color="white", edgecolor=BLUE, hatch="////", lw=.8)
    ax.text(-26.4, 0, "job runs on the node", va="center", fontsize=7.5, color="white")
    ax.text(.5, -.52, "job still recorded as running", va="center", fontsize=7, color=SOFT)
    for x, head, sub in ((0, "loss $S$", "last heartbeat"), (E, "recorded end $E$", f"$S$ + {E:.1f} min"), (L, "label $L$", f"$S$ + {L:.1f} min")):
        ax.plot([x, x], [-.25 if x == E else -.36, .78], color=INK, lw=1)
        ax.text(x, 1.24, head, ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.text(x, .84, sub, ha="center", va="bottom", fontsize=7, color=SOFT)
    ax.plot([w, w], [-2.0, .78], color=ORANGE, lw=1.4)
    ax.text(w, 1.24, "warning", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(w, .84, "30 min before $L$", ha="center", va="bottom", fontsize=7, color=SOFT)
    for y, x, t in ((-1.15, 0, f"time left to the job: {-w:.0f} min"), (-1.85, L, "nominal lead: 30 min")):
        ax.annotate("", (x, y), (w, y), arrowprops=dict(arrowstyle="<->", color=INK, lw=.9, shrinkA=0, shrinkB=0))
        ax.text(x + .5, y, t, va="center", ha="left", fontsize=7.5)
    ax.plot([0, 0], [-1.28, -.36], color=INK, lw=.7, ls=(0, (2, 2)))
    ax.plot([L, L], [-1.98, -.36], color=INK, lw=.7, ls=(0, (2, 2)))
    ax.set_xlim(-27, 31)
    ax.set_ylim(-2.1, 1.8)
    ax.axis("off")
    print("three clocks", E, L, "left", round(-w, 1))
    save(fig, "fig_three_clocks")


def clocks():
    b = pd.read_parquet(RES / "clock/s3_base.parquet")
    b = b[b.cause == "silent node"]
    m, t = (pd.read_parquet(TABLES / f"{s}_losses.parquet").sort_values("S").drop_duplicates(["a", "E", "nodes"]) for s in ("mira", "theta"))
    c = pd.read_csv(RES / "cray/h4_failures.csv")
    lag = c[(c.how == "panic") & (c.day >= "01-04")].lag.values / 60
    e, l = per_incident((b.e - b.S) / 60, b.inc), per_incident(b.labl + (b.e - b.S) / 60, b.inc)     # labl: minutes after the end of the job
    curves = [("Cray XC30\nterminal message", lag, YELLOW, "-", (.14, .92)), ("Mira\nend of job", per_incident((m.E - m.S) / 60, incidents(m.S)), ORANGE, "-", (.36, .72)),
              ("Theta\nend of job", per_incident((t.E - t.S) / 60, incidents(t.S)), AQUA, "-", (75, .58)), ("Marconi100\nend of job", e, BLUE, "-", (1.4, .10)),
              ("Marconi100\nlabel", l, BLUE, (0, (4, 1.5)), (27, .30))]
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    for name, v, col, ls, (x, y) in curves:
        v = np.sort(np.maximum(v, .01))
        ax.step(np.r_[.01, v, 2000], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", color=col, ls=ls)
        ax.text(x, y, name, fontsize=7.5, va="center", ha="left", linespacing=1.05)
        print(name.replace("\n", " "), "n", len(v), "median", round(np.median(v), 2))
    ax.set_xscale("log")
    ax.set_xlim(.015, 1500)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([1 / 60, 1 / 6, 1, 5, 15, 60, 600], ["1 s", "10 s", "1 min", "5 min", "15 min", "1 h", "10 h"])
    ax.minorticks_off()
    ax.set_xlabel("Delay between the loss of the node and the record")
    ax.set_ylabel("Share of incidents")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    save(fig, "fig_clocks")


def clock_error():
    """Loss times moved later on purpose: what the two tests then deploy, without and with a guard in the bill."""
    shifts, guards = (0, 3, 6, 9, 12, 14, 15, 16, 18, 21, 24, 27, 30), (("none", ""), ("15 min", "G15_"), ("30 min", "G30_"))
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.35), sharex=True, height_ratios=(2.3, 1))
    for c, (s, name) in enumerate((("mira", "Mira"), ("theta", "Theta"))):
        got = {}
        for g, tag in guards:
            for x in shifts:
                d = pd.read_csv(RES / f"shift/{s}_{tag}S{x}_choice.csv")
                d = d[d.standard == "tests 1 and 2"]
                got[g, x] = int((d.pick != "none").sum()), int(d.later.max())
        ax, strip = axs[0, c], axs[1, c]
        y = [got["none", x][1] for x in shifts]
        ax.plot(shifts, y, color=COLOR[name], marker="o", ms=4.5, mec="white", mew=.8, clip_on=False)
        ax.axvline(15, color=SOFT, lw=.8, ls=(0, (3, 2)))
        ax.set_title(name, loc="left", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, max(y) * 1.2)
        ax.set_xlim(-1, 31)
        ax.text(14.4, max(y) * 1.15, "required lead", ha="right", va="top", fontsize=7, color=SOFT)
        ax.text(30, max(y) * .92, f"{max(y)} counted,\nnone real", ha="right", va="top", fontsize=7.5, linespacing=1.15)
        for r, (g, _) in enumerate(guards):
            for x in shifts:
                n = got[g, x][0]
                strip.plot(x, -r, "o", ms=5, mfc=COLOR[name] if n else "white", mec=COLOR[name] if n else SOFT, mew=.8)
        strip.axvline(15, color=SOFT, lw=.8, ls=(0, (3, 2)), zorder=0)
        strip.set_ylim(-2.7, .7)
        strip.set_yticks([0, -1, -2], [f"guard {g}" if g != "none" else "no guard" for g, _ in guards] if c == 0 else [""] * 3, color=INK, fontsize=7.5)
        strip.grid(axis="y", visible=False)
        strip.tick_params(axis="y", length=0)
        strip.set_xlabel("Error of the loss time (minutes)")
        print(name, {k: v for k, v in got.items() if v[0]})
    axs[0, 0].set_ylabel("Incidents counted\nas protected")
    fig.legend([plt.Line2D([], [], ls="", marker="o", ms=5, mfc=INK, mec=INK), plt.Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=SOFT)], ["tests deploy a rule (wrong)", "tests deploy nothing (right)"],
               loc="lower center", ncol=2, frameon=False, fontsize=7.5, handletextpad=.3, columnspacing=2.5, borderaxespad=0)
    fig.tight_layout(rect=(0, .055, 1, 1), w_pad=1.5, h_pad=.6)
    save(fig, "fig_clock_error")


def effective():
    """A perfect warning at a nominal lead: how many incidents does it reach in time, and how much of the lost work does it keep?"""
    d = pd.read_csv(RES / "effective/w1_effective_lead.csv")
    d = d[d.lead <= 120]
    style = {"S": ("-", "loss of the node"), "E": ((0, (5, 1.6)), "recorded end of the job"), "L": ((0, (1, 1.3)), "monitoring label")}
    fig, axs = plt.subplots(2, 3, figsize=(6.3, 3.7), sharex=True, sharey=True)
    for c, (s, name) in enumerate((("m100", "Marconi100"), ("mira", "Mira"), ("theta", "Theta"))):
        for r, (v, lo, hi) in enumerate((("reached", "lo", "hi"), ("kept", "kept_lo", "kept_hi"))):
            ax = axs[r, c]
            for k, (ls, _) in style.items():
                g = d[(d.system == s) & (d.clock == k)]
                if len(g):
                    if r == 0:
                        ax.fill_between(g.lead, g[lo], g[hi], color=COLOR[name], alpha=.12, lw=0)
                    ax.plot(g.lead, g[v], color=COLOR[name], ls=ls, lw=1.8)
            ax.set_xlim(0, 120)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 15, 30, 60, 90, 120])
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        axs[0, c].set_title(name, loc="left", fontsize=8.5, fontweight="bold")
        axs[1, c].set_xlabel("Nominal lead (minutes)")
    axs[0, 0].set_ylabel("Incidents reached in time")
    axs[1, 0].set_ylabel("Lost node-hours kept")
    fig.legend([plt.Line2D([], [], color=INK, ls=v[0], lw=1.6) for v in style.values()], ["lead counted to the " + style["S"][1], "to the " + style["E"][1], "to the " + style["L"][1]],
               loc="upper center", ncol=3, frameon=False, fontsize=7.5, handlelength=2.6, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, .95), w_pad=1, h_pad=.8)
    save(fig, "fig_effective")


def opportunity():
    e = pd.concat([pd.read_parquet(RES / "ceiling/e3_ceiling.parquet"), pd.read_parquet(RES / "ceiling/e4_theta_ceiling.parquet")], ignore_index=True)
    print(e[["system", "incidents", "inc>=5", "inc>=15", "inc>=30", "inc>=60"]].round(3).to_string())
    names = {"Marconi100, last sign of life": "Marconi100", "Mira, first fatal event": "Mira", "Theta, fatal machine check": "Theta", "Seren": "Seren",
             "MIT Supercloud": "MIT Supercloud", "Lisa": "SURF Lisa", "Adastra": "Adastra", "CC-IN2P3 (loss in core-hours)": "CC-IN2P3"}
    e = e[e.system.isin(names)].assign(name=lambda d: d.system.map(names), v=lambda d: d["inc>=15"]).sort_values("v")
    extra = RES / "ceiling/more_systems.csv"
    if extra.exists():
        e = pd.concat([e, pd.read_csv(extra)], ignore_index=True).drop_duplicates("name", keep="last").sort_values("v")      # Mira: incidents by loss, not by recorded end
    ci = [list(map(float, str(c).strip("[]()").replace(",", " ").split())) for c in e["inc>=15_ci"]]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, .24 * len(e) + .8), width_ratios=(1.05, 1))
    y = np.arange(len(e))
    ax.hlines(y, [c[0] for c in ci], [c[1] for c in ci], color=BLUE, lw=2, alpha=.45)
    ax.plot(e.v, y, "o", color=BLUE, ms=6.5, mec="white", mew=1)
    for i, (v, n) in enumerate(zip(e.v, e.incidents)):
        ax.text(1.03, i, f"{v:.0%}", va="center", fontsize=7.5)
        ax.text(1.24, i, f"{int(n)}", va="center", fontsize=7, color=SOFT)
    ax.set_yticks(y, e.name if isinstance(e.name, pd.Series) else e["name"], color=INK)
    ax.set_xlim(0, 1.005)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_xlabel("Share of incidents")
    ax.text(1.24, len(e) - .25, "incidents", fontsize=7, color=SOFT, ha="center", va="bottom")
    q = pd.read_csv(RES / "ceiling/e7_long_leads.csv")
    for s in ("Theta", "Mira", "Stampede", "Marconi100"):
        g = q[q.system == s]
        bx.plot(g.minutes, g.running, color={**COLOR, "Stampede": GREEN}[s], label=s)
    bx.legend(frameon=False, fontsize=7.5, loc="lower left", handlelength=1.6, borderaxespad=.2)
    bx.axvline(15, color=SOFT, lw=.8, ls=(0, (3, 2)), zorder=0)
    bx.set_xscale("log")
    bx.set_xticks([1, 5, 15, 60, 360, 1440], ["1 min", "5", "15", "1 h", "6 h", "24 h"])
    bx.minorticks_off()
    bx.set_xlim(1, 2200)
    bx.set_ylim(0, 1.08)
    bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    bx.set_xlabel("Time of the warning before the loss")
    bx.set_title("Jobs already running when a warning comes", loc="left", fontsize=8)
    ax.set_title("Jobs that had run for 15 minutes", loc="left", fontsize=8)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_opportunity")


def curve():
    d = pd.read_csv(RES / "clock/f1_curve.csv")
    print(d.round(3).to_string())
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    x = np.arange(len(d))
    k = int((d.hi <= 0).sum())                       # first interval after the loss
    names = {"A": ("job history", ORANGE), "B": ("sensors", BLUE), "C": ("both", AQUA)}
    ax.axhline(.5, color=SOFT, lw=.8)
    ax.axvline(k - .5, color=INK, lw=.9)
    for s, (n, col) in names.items():
        ax.fill_between(x, d[s + "lo"], d[s + "hi"], color=col, alpha=.10, lw=0)
        ax.plot(x, d[s], color=col, marker="o", ms=4.5, mec="white", mew=.8)
    hours = lambda a, b: f"{abs(a) / 60:g} to {abs(b) / 60:g} h" if max(abs(a), abs(b)) > 90 else f"{abs(a):g} to {abs(b):g} min"
    ax.set_xticks(x, [hours(a, b) for a, b in zip(d.lo, d.hi)], rotation=35, ha="right", fontsize=7)
    late = pd.read_csv(RES / "clock/r3_all_systems.csv").set_index("record")["median"]["Marconi100, monitoring label"]
    ax.axvspan(k - .5, k - .5 + late / 10, color="#f1f1f1", lw=0, zorder=0)          # from the loss to the median label; one interval is 10 minutes
    ax.text(k - .5 + late / 20, .985, "node dead,\nlabel still\nhealthy", ha="center", va="top", fontsize=7, color=SOFT)
    ax.text((k - 1) / 2, .985, "before the loss", ha="center", va="top", fontsize=7, color=SOFT)
    ax.text(x[-1] + .6, .985, "", fontsize=7)
    for s, (n, col) in names.items():
        ax.text(x[-1] + .18, d[s].iloc[-1], n, va="center", fontsize=7.5)
    ax.set_xlim(-.4, x[-1] + 1.3)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(.4, 1)
    ax.set_ylabel("AUROC of the failing node")
    return fig, ax, d, k


def which_or_when():
    """Score of the failing unit against other busy units, by hours before the loss: lost jobs and matched jobs that were not lost."""
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.35), sharey=True)
    names = ["12\u201324 h", "6\u201312 h", "3\u20136 h", "1.5\u20133 h", "15\u201390 min", "<15 min"]
    for a, (key, name, color) in zip(ax, (("stampede", "Stampede", GREEN), ("mira", "Mira", ORANGE), ("theta", "Theta", AQUA))):
        d = pd.read_csv(RES / "learned" / f"n7_{key}.csv")
        d = d[(d.period == "later") & (d.subset == "all")].sort_values("from_h", ascending=False)
        x = np.arange(6)
        for who, c, z in (("not lost", SOFT, 2), ("lost", color, 3)):
            q = d[d.jobs == who]
            a.fill_between(x, q.lo, q.hi, color=c, alpha=.15, lw=0, zorder=z)
            a.plot(x, q.value, color=c, lw=1.5 if who == "not lost" else 2, marker="o", ms=3.5, zorder=z + 2)
        a.axhline(.5, color=SOFT, lw=.7, ls=(0, (3, 3)), zorder=1)
        a.axvspan(3.5, 4.5, color=GRID, alpha=.6, lw=0, zorder=0)
        a.set_xticks(x, names, rotation=45, ha="right")
        a.set_ylim(.3, .9)
        a.set_title(name, loc="left", fontsize=8.5, color=INK)
        a.grid(axis="x", visible=False)
    ax[0].set_ylabel("Share of other busy units\nwith a lower score")
    ax[1].set_xlabel("Time before the loss of the node")
    ax[0].annotate("lost jobs", (1, .785), (1.0, .855), fontsize=7.5, color=INK, ha="center")
    ax[0].annotate("similar jobs, not lost", (2, .64), (1.75, .578), fontsize=7.5, color=INK, ha="center", va="top")
    fig.tight_layout(w_pad=1)
    save(fig, "fig_who")


if __name__ == "__main__":
    three_clocks()
    clocks()
    clock_error()
    opportunity()
    which_or_when()
    f = curve()
    save(f[0], "fig_curve")
    effective()
