"""How often does a standard deploy single rules whose warnings fall on random units (table of the replays, rows "rules", "one by one")? A second time, without the
library and without the first engine (code/replay_engine.py).

Every warning keeps its time. Its unit is drawn at random among all units that had no random warning of this rule in the 60 minutes before. A lost job holds a random
set of units of its size; jobs of one incident hold different units. The draws are new, so the shares agree only up to chance. For the standards
that count incidents the program also gives the exact share, from the distribution of the number of incidents that random units reach.

usage: second_replays.py TABLES RESULTS OUT.csv [replays, default 1000]"""
import json
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import poisson

TABLES, RESULTS, OUT = sys.argv[1:4]
R = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
MINUTE, BUDGETS = 60.0, (0.1, 0.25, 0.5, 1, 2, 5)


def notifications(t):
    """warnings of the whole machine within 60 minutes after the first one are one notification"""
    n, until = 0, -np.inf
    for x in np.sort(t):
        if x >= until:
            n, until = n + 1, x + 3600
    return n


def incidents(S):
    """losses at most 30 minutes apart belong together; S is sorted"""
    return np.cumsum(np.r_[0, np.diff(S) > 1800])


def accepts(q, mean, level):
    """exact probability that a test at this level accepts random warnings; q: probability of every incident to be warned"""
    d = np.ones(1)
    for x in q[q > 0]:
        d = np.convolve(d, [1 - x, x])
    need = 1
    while poisson.sf(need - 1, mean) >= level:
        need += 1
    return d[need:].sum()


@njit
def replay(t, n_units, first, last, holder, incident, n_incidents, e_unit_start, e_time, seed, R):
    """incidents and events that random warnings reach. first, last: useful window of every loss; holder[l, u]: does the job of loss l hold unit u?"""
    np.random.seed(seed)
    hits, events = np.zeros(R, np.int64), np.zeros(R, np.int64)
    seen, seen_event = np.full(n_incidents, -1), np.full(len(e_time), -1)
    for r in range(R):
        silent = np.full(n_units, -1e18)
        for x in t:
            for attempt in range(20):
                u = np.random.randint(n_units)
                if x >= silent[u]:
                    break
            else:                                                              # a burst that has warned about most units: choose among the others
                free = np.flatnonzero(silent <= x)
                if len(free):
                    u = free[np.random.randint(len(free))]
            silent[u] = x + 3600
            for k in range(np.searchsorted(last, x), len(first)):              # losses are sorted, and so are the ends of their windows
                if last[k] - 75 * 60.0 > x:
                    break
                if first[k] <= x <= last[k] and holder[k, u] and seen[incident[k]] != r:
                    seen[incident[k]] = r
                    hits[r] += 1
            for k in range(e_unit_start[u], e_unit_start[u + 1]):
                if 15 * 60.0 <= e_time[k] - x <= 90 * 60.0 and seen_event[k] != r:
                    seen_event[k] = r
                    events[r] += 1
    return hits, events


out = []
for system in ("mira", "theta", "intrepid"):
    meta, rng = json.load(open(f"{TABLES}/{system}_meta.json")), np.random.default_rng(1)
    read = lambda n: pd.read_parquet(f"{TABLES}/{system}_{n}.parquet")
    t0, cut, N = meta["t0"], meta["cut"], int(meta["n_units"])
    L = read("losses")
    L = L[(L.S >= t0) & (L.S < cut)].sort_values("S")
    S, inc = L.S.to_numpy(float), incidents(L.S.to_numpy(float))
    first, last = np.maximum(S - 90 * MINUTE, L.a.to_numpy(float)), S - 15 * MINUTE
    holder = np.zeros((len(L), N), bool)
    for i in np.unique(inc):                                                   # different units for the jobs of one incident
        free = rng.permutation(N)
        for k in np.flatnonzero(inc == i):
            n = int(L.units.iloc[k])
            holder[k, free[:n]] = True
            free = free[n:] if len(free) > n else rng.permutation(N)
    ev = read("events")
    ev = ev[(ev.t >= t0) & (ev.t < cut)].sort_values(["unit", "t"])
    at = np.searchsorted(ev.unit.to_numpy(), np.arange(N + 1))
    A, days, rules = read("alerts"), (cut - t0) / 86400, {}
    A = A[(A.t >= t0) & (A.t < cut)]
    all_events, share = np.sort(ev.t.to_numpy(float)), L.units.to_numpy(float) / N
    for n, (rule, g) in enumerate(A.groupby("rule", observed=True)):
        rate, t = notifications(g.t.to_numpy(float)) / days, np.sort(g.t.to_numpy(float))
        if rate > 5:
            continue
        count = lambda lo, hi: np.maximum(np.searchsorted(t, hi, "right") - np.searchsorted(t, lo, "left"), 0)
        miss = pd.Series(count(first, last) * np.log1p(-np.minimum(share, 1 - 1e-12))).groupby(inc).sum()
        q = 1 - np.exp(miss.to_numpy())
        expected = q.sum()                                                     # Poisson mean of test 1
        expected_events = (1 - (1 - 1 / N) ** count(all_events - 90 * MINUTE, all_events - 15 * MINUTE)).sum()
        h, e = replay(t, N, first, last, holder, inc, inc.max() + 1, at, ev.t.to_numpy(float), n, R)
        p = lambda x, m: np.where(x > 0, poisson.sf(x - 1, m), 1.0)
        rules[rule] = rate, p(h, expected), p(e, expected_events), h.mean(), expected, q
    choices, exact = {"events": [], "jobs": [], "test 1": []}, {"events": [], "jobs": [], "test 1": []}
    for b in BUDGETS:
        c = [v for v in rules.values() if v[0] <= b]
        choices["events"].append(np.any([v[2] < 0.05 for v in c], axis=0).mean())
        choices["jobs"].append(np.any([v[1] < 0.05 for v in c], axis=0).mean())
        choices["test 1"].append(np.any([v[1] < 0.05 / len(c) for v in c], axis=0).mean())
        for k, level in (("jobs", 0.05), ("test 1", 0.05 / len(c))):
            exact[k].append(1 - np.prod([1 - accepts(v[5], v[4], level) for v in c]))
    theirs, real = pd.read_csv(f"{RESULTS}/replay/false_{system}_free.csv").set_index("standard"), pd.read_csv(f"{RESULTS}/replay/real_{system}_free.csv")
    for k, v in choices.items():
        out.append(dict(system=system, rules=len(rules), replays=R, quantity=f"{k}: share of the choices with a random deployment", second=np.mean(v), first=theirs.per_choice[k],
                        exact=np.mean(exact[k]) if exact[k] else np.nan))
        out.append(dict(system=system, rules=len(rules), replays=R, quantity=f"{k}: the same in the worst choice", second=np.max(v), first=theirs.worst[k],
                        exact=np.max(exact[k]) if exact[k] else np.nan))
    out.append(dict(system=system, rules=len(rules), replays=R, quantity="incidents reached by random warnings divided by the Poisson mean",
                    second=sum(v[3] for v in rules.values()) / sum(v[4] for v in rules.values()), first=real.random_hits.sum() / real.lam.sum()))
    print(system, "done", flush=True)
T = pd.DataFrame(out)
T.to_csv(OUT, index=False)
print(T.round(4).to_string())
