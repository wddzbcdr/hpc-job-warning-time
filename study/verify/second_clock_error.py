"""Second program for the experiment with late loss times (Section 4.2), written from the text of the paper. It uses neither the library nor the first program.

The loss times of Mira and Theta move later by up to 30 minutes, everything else stays. For every size of the guard the rules are chosen again on the first 60% of the period with the 95% limit per candidate, with test 1 and
with both tests, and the chosen rule is scored on the last 40%. The best checkpoint interval is chosen again as well. The guard concerns the extra checkpoints: one that was finished less than g before the recorded loss does not count.
usage: second_clock_error.py TABLES RESULTS/shift OUT.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma, poisson

T, STORED, OUT = sys.argv[1].rstrip("/") + "/", Path(sys.argv[2]), sys.argv[3]
BUDGETS, LATE, GUARDS = (.1, .25, .5, 1, 2, 5), (0, 3, 6, 9, 12, 14, 15, 16, 18, 21, 24, 27, 30), (0, 15, 30)
STORE = dict(mira=(16, 128, 4, 240), theta=(208, 1, 1, 172))                          # memory per node (GB), nodes per link, link (GB/s), file system (GB/s)
INTERVALS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, np.inf)                       # hours


def write(system, n):                                                                 # seconds for one checkpoint with 30% of the memory
    memory, per_link, link, total = STORE[system]
    return .3 * memory * n / np.minimum(link * np.ceil(np.maximum(n, 1) / per_link), total)


def thin(key, t, quiet=3600.):
    """the warnings that count: for every key the first one, then the next one that comes at least an hour later"""
    order = np.lexsort((t, key))
    key, t, kept = key[order], t[order], []
    while len(key):
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
        kept.append(order[first])
        stay = t >= np.repeat(t[first] + quiet, np.diff(np.r_[first, len(key)]))
        key, t, order = key[stay], t[stay], order[stay]
    return np.concatenate(kept) if kept else np.zeros(0, int)


class Rule:
    """the warnings of one rule in one part of the period"""
    def __init__(self, system, g, lost):
        g = g[["unit", "t", "job", "nodes"]].drop_duplicates()
        self.t = np.sort(g.t.values)
        self.notifications = len(thin(np.zeros(len(self.t)), self.t))
        on = g[g.job >= 0][["job", "t", "nodes"]].drop_duplicates(["job", "t"])
        k = on.iloc[thin(on.job.values, on.t.values)]
        self.spent = float((k.nodes * write(system, k.nodes.values.astype(float))).sum() / 3600)
        at = lambda d: (lambda i: (i[i >= 0], d.t.values[i >= 0]))(lost.index.get_indexer(d.job.values))
        self.extra, self.on = at(k), at(on)                                           # row of the lost job and time


def best_interval(system, jobs, d, late):
    """seconds; node-hours of all checkpoints and of the work lost with them on the first part"""
    run, n = (jobs.e - jobs.a).values.astype(float), jobs.nodes.values.astype(float)
    one, age, cost = write(system, n) * n / 3600, d.S.values + 60 * late - d.a.values, []
    for h in INTERVALS:
        number, kept = np.zeros(len(run)), 0
        if h < np.inf:
            number = np.floor(run / (3600 * h))
            number -= (number > 0) & (number * 3600 * h == run)                       # none at the very end of a job
            kept = np.maximum(np.floor((age - d.C.values) / (3600 * h)), 0) * 3600 * h
        cost.append((number * one).sum() + (d.n.values * np.maximum(age - kept, 0)).sum() / 3600)
    return 3600 * INTERVALS[int(np.argmin(cost))]


def judge(rule, d, late, guard, every, units):
    S, a, n, C, inc, m = d.S.values + 60 * late, d.a.values, d.n.values, d.C.values, d.inc.values, d.inc.max() + 1 if len(d) else 0
    # test 1
    lo, hi = np.maximum(S - 5400, a), S - 900
    k = np.where(hi > lo, np.searchsorted(rule.t, hi, "right") - np.searchsorted(rule.t, lo, "left"), 0)
    chance = -np.expm1(np.bincount(inc, k * np.log1p(-np.minimum(d.share.values, 1 - 1e-12)), m)).sum()
    j, t = rule.on
    hits = len(np.unique(inc[j[(t >= lo[j]) & (t <= hi[j]) & (hi[j] > lo[j])]]))
    # test 2
    j, t = rule.extra
    good = (t > a[j]) & (t + C[j] + 60 * guard <= S[j])
    last = np.full(len(d), -np.inf)
    np.maximum.at(last, j[good], t[good])
    planned = np.maximum(np.floor((S - C - a) / every), 0) * every if every < np.inf else 0                    # a scheduled checkpoint needs no guard, which can only lower the credit of a warning
    saved = np.bincount(inc, np.where(np.isfinite(last), n * np.maximum(last - a - planned, 0) / 3600, 0), m)
    y, v = saved.sum(), (saved ** 2).sum()
    return dict(hits=hits, p=float(poisson.sf(hits - 1, chance)) if hits else 1., expected=chance, saved=y, low=float(gamma.ppf(.05, y * y / v, scale=v / y)) if v > 0 else 0., spent=rule.spent, notifications=rule.notifications)


out, wrong = [], []
for system in ("mira", "theta"):
    meta = json.load(open(f"{T}{system}_meta.json"))
    t0, cut, t1 = meta["t0"], meta["cut"], meta["t1"]
    L = pd.read_parquet(f"{T}{system}_losses.parquet").dropna(subset=["a"]).sort_values("S").drop_duplicates("job")
    L = pd.DataFrame(dict(S=L.S.values, a=L.a.values.astype(float), n=L.nodes.values.astype(float), share=L.units.values / meta["n_units"], inc=(L.S.diff() > 1800).cumsum().values), index=L.job.values)
    L["C"] = write(system, L.n.values)
    A = pd.read_parquet(f"{T}{system}_alerts.parquet")
    parts = {}
    for part, x, y in (("first", t0, cut), ("last", cut, t1)):
        d = L[(L.S >= x) & (L.S < y)].copy()
        d["inc"] = pd.factorize(d.inc)[0]
        parts[part] = d, {r: Rule(system, g, d) for r, g in A[(A.t >= x) & (A.t < y)].groupby("rule")}
    days = (cut - t0) / 86400
    first, last = parts["first"], parts["last"]
    empty = Rule(system, A.iloc[:0], last[0])
    names = [r for r, x in first[1].items() if x.notifications / days <= max(BUDGETS)]
    J = pd.read_parquet(f"{T}{system}_jobs.parquet", columns=["a", "e", "nodes"])
    J = J[(J.a >= t0) & (J.a < cut)]
    intervals = {late: best_interval(system, J, first[0], late) for late in LATE}
    print(system, "best interval in hours by minutes of delay:", {k: v / 3600 for k, v in intervals.items()})
    print(f"{system}: {len(names)} rules, {len(first[0])} and {len(last[0])} lost jobs", flush=True)
    for guard in GUARDS:
        for late in LATE:
            f = STORED / f"{system}_{f'G{guard}_' if guard else ''}S{late}_choice.csv"
            theirs = pd.read_csv(f, keep_default_na=False).set_index(["budget", "standard"])
            score = {r: judge(first[1][r], first[0], late, guard, intervals[late], meta["n_units"]) for r in names}
            for b in BUDGETS:
                fit = [r for r in names if score[r]["notifications"] / days <= b]
                for standard, limit in (("jobs", .05), ("test 1", .05 / max(len(fit), 1)), ("tests 1 and 2", .05 / max(len(fit), 1))):
                    ok = [(-score[r]["hits"], score[r]["notifications"], r) for r in fit if score[r]["hits"] and score[r]["p"] < limit and (standard != "tests 1 and 2" or score[r]["low"] > score[r]["spent"])]
                    pick = min(ok)[2] if ok else "none"
                    later = judge(last[1].get(pick, empty), last[0], late, guard, intervals[late], meta["n_units"]) if ok else dict(hits=0, expected=0., saved=0., spent=0.)
                    their = theirs.loc[(b, standard)]
                    same = pick == their["pick"] and later["hits"] == int(their.later) and all(abs(later[x] - float(their[x])) <= 1e-6 * max(1, abs(float(their[x]))) for x in ("expected", "saved", "spent"))
                    out.append(dict(system=system, guard=guard, late=late, budget=b, standard=standard, pick=pick, later=later["hits"], expected=later["expected"], saved=later["saved"], spent=later["spent"], same=same))
                    if not same:
                        wrong.append((system, guard, late, b, standard, pick, their["pick"], later["hits"], int(their.later), round(later["saved"], 1), round(float(their.saved), 1), round(later["spent"], 1), round(float(their.spent), 1)))
out = pd.DataFrame(out)
out.to_csv(OUT, index=False)
print(f"{len(out)} choices, {int(out.same.sum())} equal in the rule, the incidents warned later, the number expected by chance, the savings and the cost")
for w in wrong[:25]:
    print("different:", *w)
