"""The positive control with the false warnings of real predictors (plan AI) a second time, without the library.

A real predictor of Marconi100 gives the false warnings: all its warnings at one budget. For the useful predictor each incident that
interrupts jobs is warned with a chosen probability, on all failing nodes, 30 to 40 minutes before the loss, if the job is running
by then. For the useless one the same is done with label changes of nodes without a job. Warnings within 60 minutes of the first one
form a notification. Every planted notification takes the place of one of the real predictor, drawn at random; at most half are planted.
Both compete with the three real predictors, as in second_control.py, whose functions are used here. The draws are new, so the
shares agree with the first program (toolkit/examples/m100.py, setting "false") only up to chance.

usage: second_mixed_control.py TABLES RESULTS OUT.csv [repetitions, default 3] [processes, default 1; the result does not depend on them]"""
import gc
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

TABLES, RESULTS, OUT = sys.argv[1:4]
AGAIN = int(sys.argv[4]) if len(sys.argv) > 4 else 3
PROCESSES = int(sys.argv[5]) if len(sys.argv) > 5 else 1
control = {"__name__": "second", "__file__": str(Path(__file__).resolve().parent / "second_control.py")}
sys.argv = ["", TABLES, RESULTS, OUT]
text = Path(control["__file__"]).read_text()
assert text.count("\nout = []\n") == 1, "second_control.py has changed"
exec(text.split("\nout = []\n")[0], control)                                           # its functions and tables, without its run
tests, events_, blocks, past, now, interval = (control[k] for k in ("tests", "events_", "blocks", "past", "now", "interval"))
rng = None                                                                             # every part draws from its own generator, see part()


def grouped(warnings):
    """list of notifications, each a list of its warnings (time, node)"""
    out, until = [], -np.inf
    for t, u in sorted(warnings):
        if t >= until:
            out.append([])
            until = t + 3600
        out[-1].append((t, u))
    return out


def plant(kind, recall, end):
    found = []
    for g in control["true"][kind]:
        if rng.random() < recall:
            t = g[:, 0] - 60 * rng.uniform(30, 40)
            ok = (t >= blocks.start[152]) & (t < end) & (t > g[:, 2])
            found += list(zip(t[ok].tolist(), g[ok, 1].astype(int).tolist()))
    return grouped(found)


def pick_some(items, n):
    return [items[i] for i in rng.choice(len(items), n, replace=False)] if n else []


def part(seed_and_base):
    """all choices with the false warnings of one real predictor (one of three, trained with one of three seeds)"""
    global rng
    seed, base = seed_and_base
    rng = np.random.default_rng([2712, seed, "ABC".index(base)])
    out = []
    mine = control["read"](f"marconi100_alerts_seed{seed}").query("set == @base")
    for f in range(153, 159):
        for b in (0.5, 1, 2, 5):
            a = mine[(mine.budget == b) & ((mine.part == "v") & mine.fold.isin([153, f]) | (mine.part == "t") & ((mine.fold < f - 1) | (mine.fold == f)))]
            notes = grouped(zip(a.t.tolist(), a.unit.tolist()))
            jobs = [control["on_jobs"](n) for n in notes]
            for recall in (0.1, 0.2, 0.4, 0.8):
                for _ in range(AGAIN):
                    rows, seen_events, later = {}, {}, {}
                    for kind in ("useful", "useless"):
                        right = plant(kind, recall, blocks.stop[f])
                        n = min(len(right), len(notes) // 2)
                        keep = pick_some(range(len(notes)), len(notes) - n)
                        right = pick_some(right, n)
                        w = sorted([x for i in keep for x in notes[i]] + [x for g in right for x in g])
                        j = [x for i in keep for x in jobs[i]] + [x for g in right for x in control["on_jobs"](g)]
                        before = [x for x in w if x[0] < blocks.start[f]]
                        rows[kind] = tests["table_row"]("m100", [t for t, _ in before], [x for x in j if x[0] < blocks.start[f]], past[f][0], past[f][1], control["units"], interval[f])
                        seen_events[kind] = events_["judge"]([(u, t) for t, u in before], past[f][2], control["units"], late=1800) + (rows[kind]["notifications"],)
                        held = defaultdict(list)
                        for t, job, _n in j:
                            if t >= blocks.start[f]:
                                held[job].append(t)
                        later[kind] = tests["warned_in_time"]([t for t, _ in w if t >= blocks.start[f]], held, now[f][0], control["units"])[0]
                    picks = {"events": control["by_events"]({**control["real_events"][seed, f, b], **seen_events})}
                    for standard in ("jobs", "test 1", "tests 1 and 2"):
                        picks[standard] = tests["choose"]({**control["real"][seed, f, b], **rows}, standard)
                    point = {k: {**v, "saved_low": v["saved"]} for k, v in {**control["real"][seed, f, b], **rows}.items()}      # test 2 with the point estimate
                    picks["test 1 and point estimate"] = tests["choose"](point, "tests 1 and 2")
                    out += [(base, seed, recall, s, p if p in later else "none" if p == "none" else "real model", later.get(p, 0)) for s, p in picks.items()]
    print("seed", seed, "false warnings of", base, "done", flush=True)
    return out


gc.freeze()                                                                            # the processes share the tables that are already read
with get_context("fork").Pool(PROCESSES, maxtasksperchild=1) as pool:
    out = [x for y in pool.map(part, [(seed, base) for base in "ABC" for seed in range(3)], chunksize=1) for x in y]

mine = pd.DataFrame(out, columns=["false", "seed", "recall", "standard", "pick", "later"])
theirs = pd.concat([pd.read_csv(f"{RESULTS}/control/m100_false{m}_seed{k}.csv").assign(seed=k) for m in "ABC" for k in range(3)])
theirs = theirs[theirs.standard != "always the useful one"]


def summary(d):
    g = d.groupby(["false", "recall", "standard"])
    return pd.DataFrame({"useful": g.pick.apply(lambda x: (x == "useful").mean()), "useless": g.pick.apply(lambda x: (x == "useless").mean()), "choices": g.size()})


table = summary(mine).join(summary(theirs), rsuffix="_first")
table.to_csv(OUT)
print(table.round(3).to_string())
