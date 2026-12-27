"""The choices of the event standard a second time, written from the text of the paper (Section 3.5) without the library.

Events: the candidate whose warnings precede most events of any kind by 15 to 90 minutes on the same unit, provided the count
exceeds the 95% limit of the same warnings on random units (Poisson, not corrected for the number of candidates).
Together with second_implementation.py, which covers the other three standards, every choice of the paper is made by two programs.

usage: second_events.py TABLES RESULTS OUT.csv       RESULTS: folder with the choices of the library (results/final4)"""
import json
import math
import sys
from bisect import bisect_left, bisect_right

import pandas as pd
from scipy.stats import poisson

TABLES, RESULTS, OUT = sys.argv[1:4]
BUDGETS = (0.1, 0.25, 0.5, 1, 2, 5)
EARLY, LATE, DAY = 90 * 60, 15 * 60, 86400                                   # the window before an event; Marconi100: 30 to 90 minutes before the label
read = lambda name: pd.read_parquet(f"{TABLES}/{name}.parquet")
rows = []


def notifications(times):
    """warnings of the whole machine within an hour are one message to the operator"""
    count, until = 0, -math.inf
    for t in sorted(times):
        if t >= until:
            count, until = count + 1, t + 3600
    return count


def judge(warnings, events, units, late=LATE):
    """number of events with a warning 15 to 90 minutes before on the same unit, number expected on random units, p-value"""
    by_unit = {}
    for u, t in warnings:
        by_unit.setdefault(u, []).append(t)
    for v in by_unit.values():
        v.sort()
    times, hits, expected = sorted(t for _, t in warnings), 0, 0.0
    for u, s in events:
        lo, hi = s - EARLY, s - late
        mine = by_unit.get(u, ())
        hits += bisect_right(mine, hi) > bisect_left(mine, lo)
        expected += 1 - (1 - 1 / units) ** (bisect_right(times, hi) - bisect_left(times, lo))
    return hits, expected, float(poisson.sf(hits - 1, expected)) if hits else 1.0


def pick(table):
    """most events among the candidates that exceed the limit; `table`: name -> (hits, expected, p)"""
    good = [(-h, name) for name, (h, _, p) in table.items() if p < 0.05]
    best = [n for h, n in good if h == min(good)[0]] if good else []
    return best


def compare(system, where, budget, best, theirs):
    rows.append({"system": system, "choice": where, "budget": budget, "second": "; ".join(best) if best else "none", "first": theirs,
                 "equal": theirs in best if best else theirs == "none"})


for s in ("mira", "theta", "intrepid"):
    m, alerts, events = json.load(open(f"{TABLES}/{s}_meta.json")), read(f"{s}_alerts"), read(f"{s}_events")
    first = events[(events.t >= m["t0"]) & (events.t < m["cut"])]
    places, days, table, rate = list(zip(first.unit.tolist(), first.t.tolist())), (m["cut"] - m["t0"]) / DAY, {}, {}
    for rule, g in alerts[(alerts.t >= m["t0"]) & (alerts.t < m["cut"])].groupby("rule"):
        rate[rule] = notifications(g.t.tolist()) / days
        if rate[rule] <= max(BUDGETS):
            table[rule] = judge(list(zip(g.unit.tolist(), g.t.tolist())), places, int(m["n_units"]))
    chosen = pd.read_csv(f"{RESULTS}/{s}_choice.csv").query("standard == 'events'").set_index("budget")["pick"]
    for b in BUDGETS:
        compare(s, "", b, pick({k: v for k, v in table.items() if rate[k] <= b}), chosen[b])

blocks, events = read("marconi100_blocks"), read("marconi100_events")
units = int(round(blocks.units.mean()))
for seed in ("seed0", "seed1", "seed2"):
    alerts = read(f"marconi100_alerts_{seed}")
    chosen = pd.read_csv(f"{RESULTS}/m100_choice_{seed}_partner.csv").query("standard == 'events'").set_index(["fold", "budget"])["pick"]
    for f in range(153, 159):
        # the past: blocks 152 to f - 1, where the scores of block 152 and of the block just before f come from validation parts
        past = events[(events.block >= 152) & (events.block < f) & (events.m > 0)]
        places = list(zip(past.unit.tolist(), past.t.tolist()))
        for b in BUDGETS:
            a = alerts[alerts.budget == b]
            a = a[(a.part == "v") & a.fold.isin([153, f]) | (a.part == "t") & (a.fold < f - 1)]
            table = {k: judge(list(zip(g.unit.tolist(), g.t.tolist())), places, units, late=30 * 60) for k, g in a.groupby("set")}
            compare("marconi100", f"{seed} block {f}", b, pick(table), chosen[f, b])

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out.groupby("system").equal.agg(["size", "sum"]).rename(columns={"size": "choices", "sum": "equal"}).to_string())
print(out[~out.equal].to_string() if (~out.equal).any() else "no difference")
