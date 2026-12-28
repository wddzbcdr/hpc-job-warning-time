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
# one colour per system in every figure (all five differ for colour-blind readers, too); predictors have colours of their own
BLUE, ORANGE, AQUA, PLUM, BROWN, VIOLET, GOLD, RED = "#257de0 #f47230 #00b894 #9b2d6f #8a4b12 #6a4ce2 #c98a00 #ec4647".split()
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
WHITE = dict(facecolor="white", edgecolor="none", pad=1)
COLOR = {"Marconi100": BLUE, "Mira": ORANGE, "Theta": AQUA, "Stampede": PLUM, "Intrepid": BROWN}
MARK = {"Marconi100": "o", "Stampede": "s", "Mira": "^", "Theta": "D"}                                                   # for print without colour
DASH = {"Marconi100": (0, (1.2, 1.3)), "Stampede": (0, (5, 1.4, 1.2, 1.4)), "Mira": (0, (4.5, 1.6)), "Theta": "-"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": SOFT, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .5, "lines.linewidth": 2, "pdf.fonttype": 42, "axes.axisbelow": True, "hatch.linewidth": .7})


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


def box(ax, x, y, w, h, head, text, face="white", edge=SOFT, size=7, head_size=7.8, lw=.9, gap=.17):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05", fc=face, ec=edge, lw=lw))
    ax.text(x + .07, y + h - .08, head, fontsize=head_size, fontweight="bold", va="top", ha="left", color=INK)
    ax.text(x + .07, y + h - .08 - gap, text, fontsize=size, va="top", ha="left", color=INK, linespacing=1.22)


def overview():
    """The steps of the study, the question that each step answers and the check of each step."""
    fig = plt.figure(figsize=(6.3, 3.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 6.3)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    w, g, x0 = 1.375, .135, .27
    steps = [("1  Date the loss", "Heartbeats, hardware\nevents and job tables\nput the loss $S$, the\nrecorded end $E$ and\nthe label $L$ on one axis"),
             ("2  Raise warnings", "Rules and models score\nevery unit with a job.\nThresholds give all the\nsame number of noti-\nfications per day"),
             ("3  Choose", "On earlier data, four\nstandards each pick a\npredictor or nothing:\nevents, jobs, test 1,\ntests 1 and 2"),
             ("4  Replay", "The choice runs once\non later data: which\njobs were warned in\ntime, what was saved\nand what was spent")]
    asks = [("RQ1", "How much of a nominal\nlead time reaches a\nrunning job?"), ("RQ2", "Is there a signal before\nthe loss? Does it say\nwhich job, or when?"),
            ("RQ3", "What does each stand-\nard deploy, and is the\nchoice right?"), ("RQ4", "What would help run-\nning jobs, and how much\ndata would show it?")]
    checks = ["Power readings on a\nseparate channel; loss\ntimes made wrong on\npurpose", "Healthy jobs of the\nsame age; signs that\nwe planted ourselves", "Predictors of known\nvalue; warnings moved\nin time or to random\nunits", "The same warnings on\nrandom units; the best\ncheckpoint interval"]
    for i in range(4):
        x = x0 + i * (w + g)
        box(ax, x, 1.86, w, 1.11, *steps[i], face="#eaf2fc", edge=BLUE)
        box(ax, x, .98, w, .72, *asks[i], face="white", edge=INK)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, .05), w, .77, boxstyle="round,pad=0,rounding_size=.05", fc="#f4f4f4", ec=GRID, lw=.9))
        ax.text(x + .07, .75, checks[i], fontsize=7, va="top", linespacing=1.22)
        ax.plot([x + w / 2] * 2, [1.86, 1.70], color=INK, lw=.8)
        if i < 3:
            ax.annotate("", (x + w + g - .005, 2.41), (x + w + .005, 2.41), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1, shrinkA=0, shrinkB=0, mutation_scale=8))
    for y, t in ((2.41, "Step"), (1.34, "Question"), (.435, "Check")):
        ax.text(.13, y, t, rotation=90, ha="center", va="center", fontsize=8, color=SOFT)
    save(fig, "fig_overview")


def one_failure():
    """One real node loss, chosen by a rule (ar1_typical_failure.py): what the records say and when."""
    c = pd.read_csv(RES / "clock/typical_failure.csv").iloc[0]
    p, s = pd.read_csv(RES / "clock/typical_failure_power.csv"), pd.read_csv(RES / "clock/typical_failure_scores.csv")
    E, L, x0, x1 = c.end_minutes, c.label_minutes, -62, 27
    fig, (a, b, d) = plt.subplots(3, 1, figsize=(6.3, 3.55), sharex=True, height_ratios=(1.15, 1, 1))
    for y, name, t, good, late in ((2, "node", 0, "node at work", None), (1, "job table", E, "job recorded as running", E), (0, "label", L, "label says healthy", L)):
        a.barh(y, 0 - x0, left=x0, height=.56, color=BLUE, lw=0)
        if late:
            a.barh(y, late, left=0, height=.56, color="white", edgecolor=BLUE, hatch="/////", lw=.8)
            a.text(late + .8, y, f"{late:.1f} min late", va="center", fontsize=7.5, bbox=WHITE)
        a.text(x0 + 1, y, good, va="center", color="white", fontsize=7.5)
    a.text(.8, 2, "node silent", va="center", fontsize=7.5, bbox=WHITE)
    a.set_ylim(-.5, 2.5)
    a.set_yticks([2, 1, 0], ["Heartbeat", "Job table", "Monitoring"], color=INK)
    a.tick_params(axis="y", length=0)
    a.grid(False)
    a.spines[["left", "bottom"]].set_visible(False)
    a.tick_params(axis="x", length=0)
    p = p[(p.minutes >= x0) & (p.minutes < 3)]
    b.plot(p.minutes, p.watt, color=INK, lw=.9)
    b.text(1.6, 1130, "no more readings", fontsize=7.5, va="center", bbox=WHITE)
    b.set_ylabel("Power (W)")
    b.set_ylim(400, 1850)
    s = s[s.minutes >= x0]
    d.plot(s.minutes, s.sensors_mean, color=VIOLET, marker="o", ms=4.5, mec="white", mew=.8, lw=1.6)
    first = s[s.minutes > L - .1].iloc[0]
    d.plot(first.minutes, first.sensors_mean, "o", ms=10, mfc="none", mec=RED, mew=1.4, clip_on=False)
    d.annotate("first warning,\n18.5 min after the loss", (first.minutes - 1.3, first.sensors_mean - .045), (first.minutes - 3.5, .66), fontsize=7.5, ha="center", va="center", bbox=WHITE, arrowprops=dict(arrowstyle="-", color=SOFT, lw=.7))
    d.set_ylabel("Score of the\nsensor model")
    d.set_ylim(.5, 1.05)
    d.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    d.set_xlabel("Minutes relative to the last heartbeat of the node")
    d.set_xlim(x0, x1)
    d.set_xticks(range(-60, 21, 10))
    for ax in (a, b, d):
        for x, k in ((0, INK), (E, SOFT), (L, SOFT)):
            ax.axvline(x, color=k, lw=1 if x == 0 else .8, ls="-" if x == 0 else (0, (3, 2)), zorder=0 if ax is a else 1)
    for x, t in ((0, "loss $S$"), (E, "end $E$"), (L, "label $L$")):
        a.text(x, 2.62, t, ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.align_ylabels((b, d))
    fig.tight_layout(h_pad=.5)
    print("one failure: end", E, "label", L, "of", c.candidates, "power readings", len(p))
    save(fig, "fig_one_failure")


def two_tests():
    """Both tests on one real rule of Mira (message 00080013, 30 times within 60 minutes)."""
    from math import exp, factorial
    r = pd.read_csv(RES / "final4/mira_rules.csv").set_index("name").loc["00080013 c=30"]
    q = pd.read_csv(RES / "final4/mira_choice.csv")
    later = q[(q.standard == "jobs") & (q.budget == 1)].iloc[0]
    K = 165
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.35), width_ratios=(1, 1.12))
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
    a.text(.8, .05 / K * .72, f"limit $0.05/{K}$", fontsize=7.5, va="top")
    a.text(.8, 2.2e-6, "pass", fontsize=7.5, color=INK)
    a.annotate(f"the rule: {int(r.hits)} incidents,\n$p={r.p:.4f}$, not enough", (r.hits + .1, r.p * 1.25), (4.5, .25), fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.7))
    a.set_xlabel("Incidents warned in time, $k$")
    a.set_ylabel("Chance that random boards\nwarn $k$ or more")
    a.set_title("Test 1: better than chance?", loc="left", fontsize=8.5, fontweight="bold")
    u = 1000
    ys = [3.1, 2.1, .7, -.3]
    b.barh(ys, [r.saved / u, r.spent / u, later.saved / u, later.spent / u], height=.62, color=[ORANGE, "#f9c3a4", ORANGE, "#f9c3a4"], lw=0)
    b.plot([r.saved_low / u, r.saved_high / u], [ys[0]] * 2, color=INK, lw=1)
    b.plot(r.saved_low / u, ys[0], marker="|", ms=9, color=INK, mew=1.8)
    b.text(r.saved_low / u + 8, ys[0] + .42, f"lower limit {r.saved_low / u:,.0f}", fontsize=7.5, va="bottom")
    b.text(r.spent / u + 8, ys[1], f"{r.spent / u:,.0f}, above the lower limit", fontsize=7.5, va="center")
    b.text(8, ys[2], "0", fontsize=7.5, va="center")
    b.text(later.spent / u + 8, ys[3], f"{later.spent / u:,.0f}", fontsize=7.5, va="center")
    b.set_yticks(ys, ["saved", "spent", "saved", "spent"], color=INK)
    b.tick_params(axis="y", length=0)
    b.set_ylim(-.85, 4.25)
    b.set_xlim(0, 640)
    b.grid(axis="y", visible=False)
    b.axhline(1.4, color=GRID, lw=.8)
    b.text(632, 1.52, "selection period", fontsize=7.5, color=SOFT, ha="right", va="bottom")
    b.text(632, -.62, "later period", fontsize=7.5, color=SOFT, ha="right", va="bottom")
    b.set_xlabel("Thousand node-hours")
    b.set_title("Test 2: worth the cost?", loc="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(w_pad=1.6)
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
    curves = [("Cray XC30", lag, INK, "-", (.15, .93)), ("Mira\nend of job", per_incident((m.E - m.S) / 60, incidents(m.S)), ORANGE, "-", (.122, .72)),
              ("Theta\nend of job", per_incident((t.E - t.S) / 60, incidents(t.S)), AQUA, "-", (100, .57)), ("Marconi100, end of job", e, BLUE, "-", None),
              ("Marconi100\nsolid: end of job\ndashed: label", l, BLUE, (0, (4, 1.5)), (25, .22))]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, 2.95), width_ratios=(1.32, 1))
    for name, v, col, ls, at in curves:
        v = np.sort(np.maximum(v, .01))
        ax.step(np.r_[.01, v, 2000], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", color=col, ls=ls, lw=1.8)
        if np.median(v) > .01:
            ax.plot(np.median(v), .5, "o", ms=5, color=col, mec="white", mew=.8, zorder=5)
        if at:
            ax.text(*at, name, fontsize=7.2, va="center", ha="left", linespacing=1.05)
        print(name.replace("\n", " "), "n", len(v), "median", round(np.median(v), 2))
    ax.set_xscale("log")
    ax.set_xlim(.015, 1500)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([1 / 60, 1 / 6, 1, 5, 15, 60, 600], ["1 s", "10 s", "1 min", "5", "15", "1 h", "10 h"], fontsize=7.5)
    ax.minorticks_off()
    ax.set_xlabel("Delay between the loss and the record")
    ax.set_ylabel("Share of incidents")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    ax.set_title("How late a record comes", loc="left", fontsize=8.5, fontweight="bold")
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
    bx.set_xlim(-.02, 1)
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    bx.set_xlabel("Incidents recorded 15 min\nor more after the loss")
    bx.set_title("Too late for a 15-minute lead", loc="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(w_pad=1.2)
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
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.3, .208 * len(e) + .8), width_ratios=(1.05, 1))
    y = np.arange(len(e))
    col = [COLOR.get(n, SOFT) for n in e["name"]]
    ax.hlines(y, [c[0] for c in ci], [c[1] for c in ci], color=col, lw=2, alpha=.45)
    ax.scatter(e.v, y, s=42, c=col, edgecolors="white", linewidths=1, zorder=4, clip_on=False)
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
        bx.plot(g.minutes, g.running, color=COLOR[s], ls=DASH[s], lw=1.8, label=s)
    bx.legend(frameon=False, fontsize=7.5, loc="lower left", handlelength=2.6, borderaxespad=.2)
    bx.axvline(15, ymin=.27, color=SOFT, lw=.8, ls=(0, (3, 2)), zorder=0)                    # stops above the legend
    bx.set_xscale("log")
    bx.set_xticks([1, 5, 15, 60, 360, 1440], ["1 min", "5", "15", "1 h", "6 h", "24 h"])
    bx.minorticks_off()
    bx.set_xlim(1, 2200)
    bx.set_ylim(0, 1.08)
    bx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
    bx.set_xlabel("Time of the warning before the loss")
    bx.set_title("Jobs running at the warning", loc="left", fontsize=8.5, fontweight="bold")
    ax.set_title("Jobs that had run 15 minutes", loc="left", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_opportunity")


def curve():
    """AUROC of the failing node by time; the published graph network joins as soon as its result file exists."""
    d = pd.read_csv(RES / "clock/f1_curve.csv")
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    x = np.arange(len(d))
    k = int((d.hi <= 0).sum())                       # first interval after the loss
    names = {"A": ("job history", GOLD, "o"), "B": ("sensors", VIOLET, "s"), "C": ("both", SOFT, "^")}
    late = pd.read_csv(RES / "clock/r3_all_systems.csv").set_index("record")["median"]["Marconi100, monitoring label"]
    ax.axvspan(k - .5, k - .5 + late / 10, color="#efefef", lw=0, zorder=0)          # from the loss to the median label; one interval is 10 minutes
    ax.axhline(.5, color=SOFT, lw=.8)
    ax.axvline(k - .5, color=INK, lw=.9)
    g = RES / "graafe/curve.csv"
    if g.exists():
        d = d.merge(pd.read_csv(g), on=["lo", "hi"])
        names["G"] = ("graph network", INK, "D")
    for s, (n, col, mk) in names.items():
        ax.fill_between(x, d[s + "lo"], d[s + "hi"], color=col, alpha=.10, lw=0)
        ax.plot(x, d[s], color=col, marker=mk, ms=4.5, mec="white", mew=.8, lw=1.8)
    hours = lambda a, b: f"{abs(a) / 60:g} to {abs(b) / 60:g} h" if max(abs(a), abs(b)) > 90 else f"{abs(a):g} to {abs(b):g} min"
    ax.set_xticks(x, [hours(a, b) for a, b in zip(d.lo, d.hi)], rotation=35, ha="right", fontsize=7)
    ax.text(k - .5 + late / 20, .985, "node dead,\nlabel still\nhealthy", ha="center", va="top", fontsize=7, color=SOFT)
    ax.text((k - 1) / 2, .985, "before the loss", ha="center", va="top", fontsize=7.5, color=SOFT)
    ends = sorted(((d[s].iloc[-1], n) for s, (n, _, _) in names.items()))
    last = -1
    for v, n in ends:
        v = max(v, last + .045)
        ax.text(x[-1] + .18, v, n, va="center", fontsize=7.5)
        last = v
    ax.set_xlim(-.4, x[-1] + 1.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(.4, 1)
    ax.set_ylabel("AUROC of the failing node")
    fig.tight_layout()
    save(fig, "fig_curve")


def which_or_when():
    """Left: score of the failing unit against other busy units, by hours before the loss. Right: how much more the score rises than in healthy jobs of the same age."""
    fig = plt.figure(figsize=(6.3, 2.45))
    left = fig.add_gridspec(1, 3, left=.105, right=.675, bottom=.335, top=.90, wspace=.10)
    right = fig.add_gridspec(1, 1, left=.835, right=.985, bottom=.335, top=.90)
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
        a.set_xticks(x, names, rotation=55, ha="right", rotation_mode="anchor", fontsize=7)
        a.set_ylim(.3, .9)
        a.set_title(name, loc="left", fontsize=8.5, fontweight="bold")
        a.grid(axis="x", visible=False)
        a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        if a is not ax[0]:
            a.set_yticklabels([])
    ax[0].set_ylabel("Other busy units\nwith a lower score")
    ax[1].set_xlabel("Time before the loss of the node")
    ax[0].annotate("lost jobs", (1, .785), (1.0, .855), fontsize=7.2, color=INK, ha="center")
    ax[0].annotate("similar jobs,\nnot lost", (2, .64), (1.75, .465), fontsize=7.2, color=INK, ha="center", va="top", linespacing=1.05)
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
    b.set_yticks(ys, [("" if i % 3 else r.capitalize() + ", ") + label[m] for i, (r, m) in enumerate(order)], color=INK, fontsize=7)
    b.tick_params(axis="y", length=0, pad=1)
    b.set_xlim(-.2, .2)
    b.set_ylim(ys[-1] - .7, ys[0] + .8)
    b.set_xticks([-.1, 0, .1], ["\u22120.1", "0", "0.1"])
    b.spines["left"].set_visible(False)
    b.grid(axis="y", visible=False)
    b.set_title("Rise before the loss", loc="right", fontsize=8.5, fontweight="bold")
    b.set_xlabel("AUROC, lost\nminus healthy jobs")
    save(fig, "fig_who")


def deployed():
    """What each standard deploys and what this does later: share of choices with a predictor, incidents warned in time, net node-hours, beside the same warnings on random units."""
    d = pd.read_csv(RES / "selection/by_budget.csv")
    stds, tick = ["events", "jobs", "test 1", "tests 1 and 2"], ["events", "jobs", "test 1", "both tests"]
    fig, axs = plt.subplots(3, 4, figsize=(6.3, 4.1), sharex=True, height_ratios=(1, 1.05, 1.2))
    for c, (key, name) in enumerate((("m100", "Marconi100"), ("stampede", "Stampede"), ("mira", "Mira"), ("theta", "Theta"))):
        g, col = d[d.system == key], COLOR[name]
        for i, s in enumerate(stds):
            q = g[g.standard == s]
            if not len(q):
                for r in range(3):
                    axs[r, c].text(i, .5, "n/a", transform=axs[r, c].get_xaxis_transform(), ha="center", va="center", fontsize=7, color=SOFT)
                continue
            n, of = q.deployed.sum(), q.choices.sum()
            axs[0, c].bar(i, n / of, width=.62, color=col, lw=0)
            axs[0, c].text(i, n / of + .04, f"{n}", ha="center", va="bottom", fontsize=7)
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
        axs[0, c].set_title(name, loc="left", fontsize=8.5, fontweight="bold")
        axs[0, c].text(.99, .72, f"of {int(g[g.standard == 'jobs'].choices.sum())}\nchoices", transform=axs[0, c].transAxes, ha="right", va="center", fontsize=7, color=SOFT, linespacing=1.05)
        axs[0, c].set_ylim(0, 1.22)
        axs[0, c].set_yticks([0, .5, 1])
        axs[0, c].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, 0))
        axs[1, c].set_ylim(-.25, 3.4)
        axs[1, c].set_yticks([0, 1, 2, 3])
        axs[2, c].axhline(0, color=INK, lw=.8)
        axs[2, c].set_xticks(range(4), tick, fontsize=7.2, rotation=40, ha="right", rotation_mode="anchor", color=INK)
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
               ["deployed predictor (one point per seed)", "same warnings on random units", "nothing deployed"], loc="lower center", ncol=3, frameon=False, fontsize=7.5, handletextpad=.2, columnspacing=1.8, borderaxespad=0)
    fig.tight_layout(rect=(0, .045, 1, 1), w_pad=.5, h_pad=.7)
    save(fig, "fig_deployed")


def control():
    """Predictors of known value on Marconi100: which one does each standard select? Second row: the false warnings are those of a real predictor."""
    kinds = [("useful", BLUE, "useful predictor"), ("real model", "#a9cbf5", "a real predictor"), ("none", "#dedede", "nothing"), ("useless", RED, "useless predictor")]
    rows = [("single false\nwarnings at random", "m100_partner_seed*.csv"), ("false warnings of\nreal predictors", "m100_false*_seed*.csv")]
    rows = [(n, sorted((RES / "control").glob(x))) for n, x in rows]
    rows = [(n, pd.concat([pd.read_csv(f) for f in fs])) for n, fs in rows if fs]
    fig, grid = plt.subplots(len(rows), 4, figsize=(6.3, 1.0 + 1.2 * len(rows)), sharey=True, sharex=True, squeeze=False)
    for axs, (row, d) in zip(grid, rows):
        for ax, (s, name) in zip(axs, (("events", "Events"), ("jobs", "Jobs"), ("test 1", "Test 1"), ("tests 1 and 2", "Both tests"))):
            t = d[d.standard == s].groupby("recall").pick.value_counts(normalize=True).unstack(fill_value=0)
            base = np.zeros(len(t))
            for k, col, _ in kinds:
                v = t[k].values if k in t else np.zeros(len(t))
                ax.bar(range(len(t)), v, bottom=base, width=.74, color=col, edgecolor="white", lw=.8, hatch="///" if k == "useless" else None)
                for i, (a, h) in enumerate(zip(base, v)):
                    if h >= .11 and k in ("useful", "useless"):
                        ax.text(i, a + h / 2, f"{int(h * 100 + .5 + 1e-9)}", ha="center", va="center", fontsize=7, color="white", bbox=dict(facecolor=RED, edgecolor="none", pad=.8) if k == "useless" else None)
                    elif h > 0 and k == "useful":                            # a low bar: the number stands above it
                        ax.text(i, a + h + .02, f"{int(h * 100 + .5 + 1e-9)}", ha="center", va="bottom", fontsize=7, color=INK)
                base += v
            ax.set_xticks(range(len(t)), [f"{r:g}" for r in t.index])
            if row == rows[0][0]:
                ax.set_title(name, loc="left", fontsize=8.5, fontweight="bold")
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
    fig.tight_layout(rect=(0, .38 / h, .97, 1), w_pad=.8, h_pad=.9)
    save(fig, "fig_control")


def policies():
    """Cost of failures and precautions, split into checkpoints and lost work."""
    d = pd.read_csv(RES / "policies/v6_policies_0.3_partner.csv")
    rows = [("no checkpoint", "no checkpoint"), ("best single interval", "best interval"), ("best interval + warnings 0.1 0.5", "+ warnings, recall 0.1"), ("best interval + warnings 0.4 0.5", "+ warnings, recall 0.4"),
            ("best interval + perfect warnings", "+ perfect warnings")]
    fig, axs = plt.subplots(1, 5, figsize=(6.3, 1.95), sharey=True)
    for ax, s in zip(axs, ("Marconi100", "Stampede", "Mira", "Theta", "Intrepid")):
        g = d[d.system == s].set_index("policy")
        for y, (k, _) in enumerate(rows):
            r = g.loc[k]
            ax.barh(-y, r.lost, height=.66, color=COLOR[s], lw=0)
            ax.barh(-y, r.spent, left=r.lost, height=.66, color="white", edgecolor=COLOR[s], hatch="//////", lw=.7)
            ax.text(r.total + g.loc[[k for k, _ in rows]].total.max() * .03, -y, f"{r.total:.2f}", va="center", fontsize=7)
        ax.set_xlim(0, g.loc[[k for k, _ in rows]].total.max() * 1.24)
        ax.set_title(s, loc="left", fontsize=8.5, fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
    axs[0].set_yticks(-np.arange(len(rows)), [n for _, n in rows], color=INK, fontsize=7.5)
    fig.text(.62, .14, "Percent of the node-hours used", fontsize=8, ha="center", va="bottom")
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=INK), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//////", lw=.7)], ["work lost", "checkpoints"], loc="lower center", ncol=2, frameon=False, fontsize=7.5, handlelength=1.2, handleheight=1, columnspacing=2.4, borderaxespad=0)
    fig.tight_layout(rect=(0, .20, 1, 1), w_pad=.7)
    save(fig, "fig_policies")


def months():
    """Records needed until both tests recognise a good predictor in 80% of the trials."""
    d = pd.read_csv(RES / "policies/v7_months.csv")
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.25), sharey=True)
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
        ax.set_title(f"Recall {r:g}", loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Precision of the warnings")
    axs[0].set_ylabel("Months of records")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=2.2, borderaxespad=0)
    fig.tight_layout(rect=(0, .09, 1, 1), w_pad=.9)
    save(fig, "fig_months")


def robustness():
    """Both tests under every other setting: does any real predictor pass?"""
    d = pd.read_csv(RES / "robust/summary.csv")
    d = d[d.standard == "tests 1 and 2"]
    groups = [("Useful window", [("late5", "5 to 90 min"), ("late30", "30 to 90 min"), ("early60", "15 to 60 min"), ("early180", "15 min to 3 h"), ("early1440", "15 min to 24 h")]),
              ("Merging within", [("gap10", "losses, 10 min"), ("gap60", "losses, 60 min"), ("gap180", "losses, 180 min"), ("merge30", "warnings, 30 min"), ("merge120", "warnings, 120 min")]),
              ("Checkpoints", [("phi10", "10% of memory"), ("phi100", "100% of memory"), ("never", "no schedule"), ("half", "half interval"), ("double", "double interval"), ("guard15", "15 min guard")]),
              ("Loss", [("Sminus5", "5 min early"), ("Splus5", "5 min late"), ("Splus15", "15 min late"), ("ended15", "short delay"), ("lostnode", "any dead node"), ("task", "task, not job")])]
    systems = ["m100", "stampede", "mira", "theta", "intrepid"]
    names = {"m100": "Marconi100", "stampede": "Stampede", "mira": "Mira", "theta": "Theta", "intrepid": "Intrepid"}
    fig, axs = plt.subplots(1, 4, figsize=(6.3, 1.9))
    for ax, (title, rows) in zip(axs, groups):
        for y, (key, label) in enumerate(rows):
            for x, s in enumerate(systems):
                q = d[(d.setting == key) & (d.system == s)]
                if not len(q):
                    continue
                n = int(q.deployed.iloc[0])
                c = COLOR.get(names[s], SOFT)
                ax.plot(x, -y, "o", ms=5.5, mfc=c if n else "white", mec=c, mew=1.1)
        ax.set_yticks(-np.arange(len(rows)), [l for _, l in rows], color=INK, fontsize=7.2)
        ax.set_ylim(-5.6, .6)
        ax.set_xlim(-.6, 4.6)
        ax.set_xticks([])
        ax.grid(False)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=8, fontweight="bold", loc="left")
    H = lambda c, f: plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=c if f else "white", mec=c, mew=1.1)
    fig.legend([H(COLOR.get(names[s], SOFT), False) for s in systems] + [H(INK, True)], [names[s] for s in systems] + ["tests deploy a rule"], loc="lower center", ncol=6, frameon=False, fontsize=7.5, handletextpad=.1, columnspacing=1.3, borderaxespad=0)
    fig.tight_layout(rect=(0, .07, 1, 1), w_pad=.6)
    save(fig, "fig_robust")


if __name__ == "__main__":
    overview()
    one_failure()
    two_tests()
    clocks()
    clock_error()
    effective()
    opportunity()
    curve()
    which_or_when()
    deployed()
    control()
    policies()
    months()
    robustness()
