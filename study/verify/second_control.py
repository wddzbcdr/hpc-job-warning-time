"""The positive control on Marconi100 (Table "Positive control on Marconi100") a second time, without the library.

Useful synthetic predictor: warns all failing nodes of a share r of the incidents that interrupt jobs, 30 to 40 minutes before the
loss; as many false notifications, each one warning at a random time on a random node; whole notifications are dropped at
random if there are more than the budget allows. Useless predictor: the same for label changes of nodes without a job. Both
compete with the three real predictors, whose rows are read from the choices of the paper (second_implementation.py checks them).
The draws are new, so the shares agree only up to chance.

usage: second_control.py TABLES RESULTS OUT.csv [repetitions, default 50]"""
import bisect
import sys
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLES, RESULTS, OUT = sys.argv[1:4]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 50


def functions_of(name, first_line_of_the_run):
    """the text of another program up to the line at which it starts to compute"""
    text = (HERE / name).read_text()
    assert text.count(first_line_of_the_run) == 1, f"{name} has changed"
    return text.split(first_line_of_the_run)[0]


# functions of the two other second programs: accounts of the tests, and the count of the event standard
tests, events_ = {"__name__": "second"}, {"__name__": "second"}
sys.argv = ["", TABLES, f"{RESULTS}/final4"]
exec(functions_of("second_implementation.py", "\nfor s in SYSTEMS:"), tests)
sys.argv = ["", TABLES, f"{RESULTS}/final4", "none"]
exec(functions_of("second_events.py", '\nfor s in ("mira", "theta", "intrepid"):'), events_)
read, rng = tests["read"], np.random.default_rng(27)

blocks, losses, labels = read("marconi100_blocks").set_index("block"), read("marconi100_losses"), read("marconi100_events")
losses["incident"] = tests["number_incidents"](losses.E.tolist())
units, start, stop = int(round(blocks.units.mean())), blocks.start[152], blocks.stop[158]
d = read("marconi100_job_rows").sort_values(["unit", "a"])                     # all jobs of a node stand together, in the order of their start
compact = lambda x: array("q", x.to_numpy("i8").tobytes())                     # ten million rows: plain lists would need 2 GB
begins, ends, names, sizes = (compact(d[c]) for c in ("a", "e", "job", "nodes"))
nodes_, first = np.unique(d.unit.to_numpy(), return_index=True)
rows_on = dict(zip(nodes_.tolist(), zip(first.tolist(), np.r_[first[1:], len(d)].tolist())))      # node -> its rows
longest = d.e.sub(d.a).groupby(d.unit).max().to_dict()
del d


def on_jobs(warnings):
    out = []
    for t, u in warnings:
        if u not in rows_on:
            continue
        low, high = rows_on[u]
        i = bisect.bisect_right(begins, t, low, high) - 1
        while i >= low and begins[i] >= t - longest[u]:
            if ends[i] > t:
                out.append((t, names[i], sizes[i]))
            i -= 1
    return out


true = {"useful": [g[["S", "unit", "a"]].to_numpy(float) for _, g in losses.groupby("incident")],
        "useless": [np.c_[g.t, g.unit, np.full(len(g), -np.inf)] for _, g in labels[~labels.job].groupby("t")]}


def predictor(kind, recall, budget):
    parts = []
    for g in true[kind]:
        if rng.random() < recall:
            t = g[:, 0] - 60 * rng.uniform(30, 40)
            ok = (t >= start) & (t < stop) & (t > g[:, 2])                     # the job must be running
            if ok.any():
                parts.append(list(zip(t[ok].tolist(), g[ok, 1].astype(int).tolist())))
    parts += [[(rng.uniform(start, stop), int(rng.integers(units)))] for _ in range(len(parts))]
    rate = tests["count_notifications"]([t for p in parts for t, _ in p]) / ((stop - start) / 86400)
    if rate > budget:
        parts = [p for p in parts if rng.random() < budget / rate]
    return sorted(x for p in parts for x in p)


# the past of every test block
use = losses[losses.m > 0]
past, now, interval = {}, {}, {153: 16, 154: 16, 155: np.inf, 156: np.inf, 157: np.inf, 158: np.inf}      # hours, from second_implementation.py
for f in range(153, 159):
    for where, d in ((past, use[(use.block >= 152) & (use.block < f)]), (now, use[use.block == f])):
        where[f] = tests["rows_of"](d, "S", "a", "job", "units", "incident"), tests["lost_jobs"](d, d.incident.tolist())
    e = labels[(labels.block >= 152) & (labels.block < f) & (labels.m > 0)]
    past[f] += (list(zip(e.unit.tolist(), e.t.tolist())),)
real, real_events = {}, {}
for k in range(3):
    s = pd.read_csv(f"{RESULTS}/final4/m100_scores_seed{k}_partner.csv")
    A = read(f"marconi100_alerts_seed{k}")
    for f in range(153, 159):
        for b in (0.5, 1, 2, 5):
            real[k, f, b] = s[(s.fold == f) & (s.budget == b)].set_index("name").to_dict("index")
            a = A[(A.budget == b) & ((A.part == "v") & A.fold.isin([153, f]) | (A.part == "t") & (A.fold < f - 1))]
            real_events[k, f, b] = {m: events_["judge"](list(zip(g.unit.tolist(), g.t.tolist())), past[f][2], units, late=1800)
                                    + (tests["count_notifications"](g.t.tolist()),) for m, g in a.groupby("set")}


def by_events(rows):
    """rows: name -> (events warned, expected, p, notifications)"""
    good = [(-h, n, name) for name, (h, _, p, n) in rows.items() if p < 0.05]
    return min(good)[2] if good else "none"


out = []
for recall in (0.1, 0.2, 0.4, 0.8):
    for _ in range(REPS):
        for f in range(153, 159):
            for b in (0.5, 1, 2, 5):
                made = {k: predictor(k, recall, b) for k in ("useful", "useless")}
                rows, seen_events, later = {}, {}, {}
                for k, w in made.items():
                    before = [x for x in w if x[0] < blocks.start[f]]
                    rows[k] = tests["table_row"]("m100", [t for t, _ in before], on_jobs(before), past[f][0], past[f][1], units, interval[f])
                    seen_events[k] = events_["judge"]([(u, t) for t, u in before], past[f][2], units, late=1800) + (rows[k]["notifications"],)
                    after = [x for x in w if blocks.start[f] <= x[0] <= blocks.stop[f]]
                    jobs_after = defaultdict(list)
                    for t, job, _ in on_jobs(after):
                        jobs_after[job].append(t)
                    later[k] = tests["warned_in_time"]([t for t, _ in after], jobs_after, now[f][0], units)[0]
                for seed in range(3):
                    picks = {"events": by_events({**real_events[seed, f, b], **seen_events})}
                    for standard in ("jobs", "test 1", "tests 1 and 2"):
                        picks[standard] = tests["choose"]({**real[seed, f, b], **rows}, standard)
                    out += [(recall, seed, s, p if p in made else "none" if p == "none" else "real model", later.get(p, 0)) for s, p in picks.items()]
    print("recall", recall, "done", flush=True)

mine = pd.DataFrame(out, columns=["recall", "seed", "standard", "pick", "later"])
theirs = pd.concat([pd.read_csv(f"{RESULTS}/control/m100_partner_seed{k}.csv").assign(seed=k) for k in range(3)])


def summary(d):
    g = d.groupby(["recall", "standard"])
    return pd.DataFrame({"useful": g.pick.apply(lambda x: (x == "useful").mean()), "useless": g.pick.apply(lambda x: (x == "useless").mean()), "warned": g.later.mean()})


table = summary(mine).join(summary(theirs), rsuffix="_first")
table["choices"] = len(mine) // 48
table.to_csv(OUT)
print(table.round(3).to_string())
