"""How often does a standard deploy learned models or single rules whose warnings fall on random units (table of the replays)? A second time, from the text of the paper, without the
library and without the first engine (code/replay_engine.py, code/ab5_replay.py).

Every warning keeps its time. Its unit is drawn at random among the units that were scored at that moment and had no random warning of the same model in the 60 minutes before. An incident is
reached if a drawn unit holds one of its lost jobs 15 to 90 minutes before the loss. The number of incidents is tested like that of a real model. The draws are new, so the shares agree only up
to chance. On Marconi100 the program also counts label events, and it computes the account of test 2 for every draw that passes test 1.

With RACKS the warnings of one rack at one time stay together: they fall on random units of one random rack that has enough of them.

usage: second_model_replays.py TABLES RESULTS WORK OUT.csv FAMILY [DRAWS [RULE|- [RACKS]]]     FAMILY: m100_seed0 m100_seed1 m100_seed2 stampede mira_models theta_models, single rules: mira theta intrepid
RULE repeats a rule of the first engine that differs from the account of the real warnings. Theta: path of the job table with the column LOCATION; a warning on a blade then reaches every job there and
not only the one that the table of the models names. Stampede: "once"; a job that loses hosts at two times more than half an hour apart then counts only the first time.
WORK: folder with the scores of the models (b4_seed0.npz ..., learn/, fresco/); environment variable SLOTS: path of cache_main.npz (Marconi100)
Single rules: a warning can fall on every unit that ever held a job, and warnings of the same minute belong together. WORK: folder with the public job tables (jobs.parquet, theta_jobs.parquet) and
warn.npz, which holds the names of the node boards of Mira"""
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import gamma, poisson

TABLES, RESULTS, WORK, OUT, FAMILY = sys.argv[1:6]
R, RULE = int(sys.argv[6]) if len(sys.argv) > 6 else 1000, sys.argv[7].strip("-") if len(sys.argv) > 7 else ""
RACKS = len(sys.argv) > 8
MODE = "rack" if RACKS else "free"
RULES = FAMILY in ("mira", "theta", "intrepid")
MINUTE, HOUR, DAY, BUDGETS = 60., 3600., 86400., (.1, .25, .5, 1, 2, 5)
read = lambda name: pd.read_parquet(f"{TABLES}/{name}.parquet")
began = time.time()


@njit
def draw(seed, t, at, pool, start, stop, quiet, u):
    """a random scored unit for every warning; quiet[unit]: no new warning before this time"""
    np.random.seed(seed)
    for k in range(len(t)):
        lo, n = start[at[k]], stop[at[k]] - start[at[k]]
        for _ in range(1000):
            u[k] = pool[lo + np.random.randint(n)]
            if quiet[u[k]] <= t[k]:
                break
        quiet[u[k]] = t[k] + 3600
    for k in range(len(t)):
        quiet[u[k]] = -1e18


@njit
def draw_racks(seed, t, at, group, pool, racks, start, stop, quiet, u):
    """the same for whole racks; warnings are sorted by moment and rack (group), units of the pool by moment and rack (racks)"""
    np.random.seed(seed)
    i = 0
    while i < len(t):
        j = i
        while j < len(t) and at[j] == at[i] and group[j] == group[i]:
            j += 1
        lo, hi = start[at[i]], stop[at[i]]
        a, b = lo, hi                                                              # if no rack has enough units, any unit will do
        for _ in range(60):
            g = racks[lo + np.random.randint(hi - lo)]                             # a rack counts as often as it has units
            x, y = lo + np.searchsorted(racks[lo:hi], g, side="left"), lo + np.searchsorted(racks[lo:hi], g, side="right")
            free = 0
            for w in range(x, y):
                free += quiet[pool[w]] <= t[i]
            if free >= j - i:
                a, b = x, y
                break
        for k in range(i, j):
            for _ in range(1000):
                u[k] = pool[a + np.random.randint(b - a)]
                if quiet[u[k]] <= t[k]:
                    break
            quiet[u[k]] = t[k] + 3600
        i = j
    for k in range(len(t)):
        quiet[u[k]] = -1e18


@njit
def reached(t, u, useful, first, lo, hi, what, seen, stamp):
    """how many different things (incidents, events) have a window lo..hi on a warned unit that contains the warning; useful: numbers of the warnings that lie in a window of any unit"""
    n = 0
    for k in useful:
        a, b = first[u[k]], first[u[k] + 1]
        for w in range(b - 1, a - 1, -1) if b - a < 4 else range(a + np.searchsorted(lo[a:b], t[k], side="right") - 1, a - 1, -1):
            if lo[w] < t[k] - 7200:                                                # windows are shorter than two hours and sorted by their start
                break
            if lo[w] <= t[k] <= hi[w] and seen[what[w]] != stamp:
                seen[what[w]] = stamp
                n += 1
    return n


def in_a_window(t, w):
    """numbers of the warnings that lie in the window of at least one unit"""
    lo, hi = np.sort(w[1]), np.sort(w[2])
    return np.flatnonzero(np.searchsorted(lo, t, "right") > np.searchsorted(hi, t, "left"))


@njit
def replays(R, seed, t, at, group, pool, racks, start, stop, units, useful1, w1, useful2, w2):
    quiet, u, a, b = np.full(units, -1e18), np.empty(len(t), np.int64), np.zeros(R, np.int64), np.zeros(R, np.int64)
    s1, s2 = np.full(len(w1[1]) + 1, -1), np.full(len(w2[1]) + 1, -1)
    for r in range(R):
        if len(group):
            draw_racks(seed + r, t, at, group, pool, racks, start, stop, quiet, u)
        else:
            draw(seed + r, t, at, pool, start, stop, quiet, u)
        a[r], b[r] = reached(t, u, useful1, *w1, s1, r), reached(t, u, useful2, *w2, s2, r)
    return a, b


def windows(unit, lo, hi, what, units):
    """windows in the order of the units, with the first window of every unit"""
    unit, lo, hi, what = (np.asarray(x) for x in (unit, lo, hi, what))
    keep = hi > lo if len(unit) else np.zeros(0, bool)
    unit, lo, hi, what = unit[keep].astype("int64"), lo[keep].astype(float), hi[keep].astype(float), what[keep]
    o = np.lexsort((lo, unit))
    return np.searchsorted(unit[o], np.arange(units + 1)), lo[o], hi[o], pd.factorize(what[o])[0].astype("int64")


def incidents(times):
    """1, 1, 2, ...: a new incident starts more than half an hour after the loss before; times are sorted"""
    return np.cumsum(np.r_[0, np.diff(times) > 1800])


def poisson_mean(t, L, N):
    """number of incidents that the warnings would reach if each fell on one of N units at random"""
    t, lo, hi = np.sort(t), np.maximum(L.S.values - 90 * MINUTE, L.a.values), L.S.values - 15 * MINUTE
    k = np.where(hi > lo, np.searchsorted(t, hi, "right") - np.searchsorted(t, lo, "left"), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        miss = k * np.log1p(-np.minimum(L.units.values / N, 1))
    return float((1 - np.exp(pd.Series(np.where(k > 0, miss, 0.)).groupby(L.inc.values).sum())).sum())


p_value = lambda n, mean: np.where(n > 0, poisson.sf(n - 1, mean), 1.)
NOTHING = windows([], [], [], [], 1)
sets = {}                                                                          # choice -> (candidates {name: (t, at, mean, windows of incidents, windows of events, mean of events)}, block)
account = None

if FAMILY.startswith("m100"):
    tag = FAMILY.split("_")[1]
    blocks, A, L, E, J = read("marconi100_blocks").set_index("block"), read(f"marconi100_alerts_{tag}"), read("marconi100_losses"), read("marconi100_events"), read("marconi100_job_rows")
    N, L = int(round(blocks.units.mean())), L[L.m > 0].sort_values("S")
    c = np.load(os.environ.get("SLOTS", f"{WORK}/cache_main.npz"))
    T, FIRST = int(c["T"]), int(c["t0"])
    key = np.load(f"{WORK}/b4_{tag}.npz")["key"]
    slot, node = key % T, key // T
    o = np.argsort(slot, kind="stable")
    pool, edge = node[o].astype("int64"), np.searchsorted(slot[o], np.arange(T + 1))
    del key, slot, node, o
    units, rack = int(max(pool.max(), J.unit.max(), E.unit.max())) + 1, c["nodes"].astype("int64") // 20              # 20 nodes in a rack
    for f in range(153, 159):
        l = L[(L.block >= 152) & (L.block < f)].drop_duplicates("job")
        l = l.assign(inc=pd.factorize(l.inc)[0])
        h = J[J.job.isin(l.job)].merge(l[["job", "S", "a", "inc"]], on="job", suffixes=("", "_lost"))
        w1 = windows(h.unit, np.maximum(np.maximum(h.S - 90 * MINUTE, h.a_lost), h.a), np.minimum(h.S - 15 * MINUTE, h.e - 1e-3), h.inc, units)
        ev = E[(E.block >= 152) & (E.block < f)].reset_index(drop=True)
        w2 = windows(ev.unit, ev.t - 90 * MINUTE, ev.t - 30 * MINUTE, ev.index, units)
        for b in BUDGETS:
            x, c = A[A.budget == b], {}
            for model in "ABC":
                y = x[(x["set"] == model) & ((x.part == "v") & x.fold.isin((153, f)) | (x.part == "t") & (x.fold < f - 1))].sort_values("t")
                if len(y):
                    t = y.t.values.astype(float)
                    k = np.searchsorted(t, ev.t.values - 30 * MINUTE, "right") - np.searchsorted(t, ev.t.values - 90 * MINUTE, "left")
                    c[model] = t, np.rint(t / 900).astype("int64") - FIRST - 1, poisson_mean(t, l, N), w1, w2, float((1 - (1 - 1 / N) ** k).sum()), rack[y.unit.values]
            sets[f"{f}|{b:g}"] = c, l
    pools = pool, rack[pool], edge[:-1], edge[1:]

    # the account of test 2, for the draws that pass test 1
    J = J.sort_values(["unit", "a"], kind="stable")
    rows = tuple(J[x].values.astype(y) for x, y in (("a", float), ("e", float), ("job", "int64"), ("nodes", float)))
    first_row, longest, jobs = np.searchsorted(J.unit.values, np.arange(units + 1)), float((J.e - J.a).max()), int(J.job.max()) + 1
    WRITE, INTERVAL = 2 * .3 * 320 / 2, {153: 16 * HOUR, 154: 16 * HOUR}           # own disk and partner node, 2 GB/s; best schedule before each block (none from block 155 on)

    def account(t, u, l, every):
        """node-hours of all checkpoints, and node-hours saved in every incident"""
        a, e, job, nodes = rows
        lost, free_from, spent, best = {r.job: r for r in l.itertuples()}, {}, 0., {}
        for x, v in zip(t, u):
            i = np.searchsorted(a[first_row[v]:first_row[v + 1]], x, "right") + first_row[v] - 1
            while i >= first_row[v] and a[i] >= x - longest:
                j = int(job[i])
                if e[i] > x and x >= free_from.get(j, -np.inf):
                    free_from[j], spent = x + 3600, spent + WRITE / 3600 * nodes[i]
                    if j in lost and lost[j].a < x <= lost[j].S - WRITE:
                        best[j] = x
                i -= 1
        saved = {}
        for j, x in best.items():
            r = lost[j]
            planned = r.a + (np.floor(max(r.S - WRITE - r.a, 0) / every) * every if every else 0)
            saved[r.inc] = saved.get(r.inc, 0) + r.nodes * max(x - planned, 0) / 3600
        return spent, np.array([x for x in saved.values() if x > 0])

elif FAMILY == "stampede":
    m, A, L = json.load(open(f"{TABLES}/stampede_meta.json")), read("stampede_alerts"), read("stampede_losses")
    N, A, L = int(m["n_units"]), A[A.part == "cand"].sort_values("t"), L.sort_values("S")
    L = L.assign(inc=incidents(L.S.values))
    L = L[(L.S >= m["start"]) & (L.S < m["cut"])].drop_duplicates(["inc", "job"])      # a job can lose hosts at two times
    d = pd.read_parquet(f"{WORK}/fresco/S_all.parquet", columns=["jid", "host", "a", "e"])
    hosts = np.sort(d.host.unique())
    units = len(hosts)
    d = d[d.jid.isin(L.job)].merge((L.drop_duplicates("job") if RULE else L)[["job", "S", "a", "inc"]].rename(columns=dict(job="jid", a="a_lost")), on="jid")
    w1 = windows(np.searchsorted(hosts, d.host), np.maximum(d.S - 90 * MINUTE, d.a_lost), d.S - 15 * MINUTE, d.inc, units)
    slot, unit = [], []
    for f in sorted(glob.glob(f"{WORK}/fresco/m/score_*.npz")):
        z = np.load(f)
        k = (z["t"] >= m["start"]) & (z["t"] < m["cut"] + DAY)
        slot.append((z["t"][k] // 1800).astype("int64")), unit.append(np.searchsorted(hosts, z["host"][k]))
    slot, unit = np.concatenate(slot), np.concatenate(unit)
    o = np.argsort(slot, kind="stable")
    base = int(slot.min())
    edge = np.searchsorted(slot[o], np.arange(base, slot.max() + 2))
    rack = np.arange(units) // 40                                                  # 40 nodes in a rack
    pools = unit[o].astype("int64"), rack[unit[o]], edge[:-1], edge[1:]
    for (seed, b), g in A.groupby(["seed", "budget"]):
        sets[f"{seed}|{b:g}"] = {k: (x.t.values.astype(float), (x.t.values // 1800).astype("int64") - base, poisson_mean(x.t.values, L, N), w1, NOTHING, 0., rack[x.unit.values]) for k, x in g.groupby("model")}, L

elif RULES:
    m, A, E, L = json.load(open(f"{TABLES}/{FAMILY}_meta.json")), read(f"{FAMILY}_alerts"), read(f"{FAMILY}_events"), read(f"{FAMILY}_losses")
    start, cut, N, ledger = m["t0"], m["cut"], int(m["n_units"]), pd.read_csv(f"{RESULTS}/ledger/{FAMILY}_jobs.csv")
    zero = pd.Timestamp({"mira": "2013-01-01", "intrepid": "2012-01-01", "theta": "1970-01-01"}[FAMILY])
    assert len(L) == len(ledger) and np.abs((pd.to_datetime(ledger.start_utc) - zero).dt.total_seconds().values - L.a.values).max() < 2, "the list of lost jobs is in the same order"
    if FAMILY == "mira":                                                           # partition -> midplanes -> node boards
        boards = np.array([str(b) for b in np.load(f"{WORK}/warn.npz")["boards"]])
        inside = {p: np.flatnonzero(np.isin([b[:6] for b in boards], str(x).split())) for p, x in pd.read_csv(f"{RESULTS}/checks/mira_partitions.csv").set_index("partition").list.items()}
        x = pd.read_parquet(f"{WORK}/jobs.parquet", columns=["COBALT_JOBID", "LOCATION"])
        at_job = x.drop_duplicates("COBALT_JOBID").set_index("COBALT_JOBID").LOCATION.str.strip()
        holds = [inside[at_job[j]] for j in ledger.job_id]
        ever, rack = np.unique(np.concatenate([inside[p] for p in at_job.unique() if p in inside])), pd.factorize(np.array([b[:3] for b in boards]))[0]
    elif FAMILY == "theta":                                                        # lists of nodes, 192 nodes in a rack
        x = pd.read_parquet(f"{WORK}/theta_jobs.parquet", columns=["COBALT_JOBID", "LOCATION"])
        nodes = lambda text: np.unique(np.concatenate([np.arange(int(a), int(b or a) + 1) for a, b in re.findall(r"(\d+)(?:-(\d+))?", str(text))] or [np.zeros(0, "int64")]))
        at_job = x[x.COBALT_JOBID.isin(ledger.job_id)].drop_duplicates("COBALT_JOBID").set_index("COBALT_JOBID").LOCATION
        holds, ever = [nodes(at_job[j]) for j in ledger.job_id], np.zeros(5000, bool)
        for text in x.LOCATION.dropna().unique():
            for a, b in re.findall(r"(\d+)(?:-(\d+))?", text):
                ever[int(a):int(b or a) + 1] = True
        ever, rack = np.flatnonzero(ever[:4608]), np.arange(4608) // 192
    else:                                                                          # midplanes of 16 node boards, 32 boards in a rack
        x = read("intrepid_rows")
        held = x.groupby("job").mp.unique()
        boards = lambda mp: (np.unique(mp)[:, None] * 16 + np.arange(16)).ravel()
        holds, ever, rack = [boards(held[j]) for j in L.job], boards(x.mp.unique()), np.arange(1280) // 32
    units, L = len(rack), L.assign(row=np.arange(len(L))).sort_values("S", kind="stable")
    L = L[(L.S >= start) & (L.S < cut)]
    L = L.assign(inc=incidents(L.S.values))
    size = np.array([len(holds[i]) for i in L.row])
    print("lost jobs", len(L), "of which hold another number of units than in the table", int((size != L.units.values).sum()), "| units that can be drawn", len(ever), "| racks", rack.max() + 1, flush=True)
    r = np.repeat(np.arange(len(L)), size)
    w1 = windows(np.concatenate([holds[i] for i in L.row]), np.maximum(L.S.values - 90 * MINUTE, L.a.values)[r], (L.S.values - 15 * MINUTE)[r], L.inc.values[r], units)
    ev = E[(E.t >= start) & (E.t < cut)].reset_index(drop=True)
    w2 = windows(ev.unit, ev.t - 90 * MINUTE, ev.t - 15 * MINUTE, ev.index, units)
    ever = ever[np.lexsort((ever, rack[ever]))].astype("int64")
    minutes = int((cut - start) // 60) + 2
    pools = ever, rack[ever].astype("int64"), np.zeros(minutes, "int64"), np.full(minutes, len(ever))
    c, rate = {}, {}
    for name, g in A[(A.t >= start) & (A.t < cut)].groupby("rule", observed=True):
        t, until, n = np.sort(g.t.values.astype(float)), -np.inf, 0
        for x in t:                                                                # warnings of the whole machine within an hour are one notification
            if x >= until:
                n, until = n + 1, x + 3600
        rate[name] = n / ((cut - start) / DAY)
        if rate[name] <= 5:
            g = g.sort_values("t")
            t = g.t.values.astype(float)
            k = np.searchsorted(t, ev.t.values - 15 * MINUTE, "right") - np.searchsorted(t, ev.t.values - 90 * MINUTE, "left")
            c[name] = t, (t // 60 - start // 60).astype("int64"), poisson_mean(t, L, N), w1, w2, float((1 - (1 - 1 / N) ** k).sum()), rack[g.unit.values].astype("int64")
    for b in BUDGETS:
        sets[f"{b:g}"] = {k: v for k, v in c.items() if rate[k] <= b}, L

else:
    system = FAMILY.split("_")[0]
    m, L = json.load(open(f"{TABLES}/{system}_meta.json")), read(f"{system}_losses")
    start, cut, N = m["t0"] + .3 * (m["t1"] - m["t0"]), m["cut"], int(m["n_units"])
    L = L[(L.S >= start) & (L.S < cut)].sort_values("S").drop_duplicates("job")
    L = L.assign(inc=incidents(L.S.values))
    q, z = np.load(f"{WORK}/learn/{system}_in.npz"), np.load(f"{WORK}/learn/{system}_scores.npz")
    base, place, on, begin = float(q["base"]), q["holder"], q["jat"], q["ja"]      # on[hour, place]: the job that holds the place at the full hour; place[unit]
    assert np.abs(begin[L.job.values.astype(int)] + base - L.a.values).max() < 2, "the numbers of the jobs mean the same in both tables"
    units, w, blades = len(place), [], {}
    if RULE:                                                                       # all blades in the node list of a job; four nodes are one blade
        x = pd.read_parquet(RULE, columns=["a", "LOCATION"]).sort_values("a").reset_index(drop=True).LOCATION
        for j in L.job.values.astype(int):
            parts = [p.partition("-") for p in str(x[j]).split(",")]
            blades[j] = sorted({n // 4 for a, _, b in parts if a.isdigit() and (b.isdigit() or not b) for n in range(int(a), int(b or a) + 1)})
    for r in L.itertuples():
        for h in range(int(np.ceil((max(r.S - 90 * MINUTE, r.a) - base) / 3600)), int(np.floor((r.S - 15 * MINUTE - base) / 3600)) + 1):
            for u in blades[int(r.job)] if RULE else np.flatnonzero(on[h][place] == int(r.job)):
                w.append((u, base + 3600 * h - 1, base + 3600 * h + 1, r.inc))
    w1 = windows(*zip(*w), units)
    hours = np.arange(int(np.floor((start - base) / 3600)), int(np.ceil((cut - base) / 3600)) + 1)
    busy = on[hours][:, place] >= 0
    edge = np.r_[0, np.cumsum(busy.sum(1))]
    rack = pd.factorize(q["rack"], sort=True)[0].astype("int64")
    pool = np.nonzero(busy)[1].astype("int64")
    pools = pool, rack[pool], edge[:-1], edge[1:]
    if RACKS and (np.diff(rack) < 0).any():
        o = np.lexsort((pool, rack[pool], np.repeat(np.arange(len(hours)), np.diff(edge))))
        pools = pool[o], rack[pool[o]], edge[:-1], edge[1:]
    for seed in (0, 1, 2):
        for b in BUDGETS:
            c = {}
            for model in ("job", "hw", "both"):
                x = z[f"top|{model}|{seed}|cv|0"]                                  # hour, unit, score, job
                top = np.sort(pd.Series(x[:, 2]).groupby(x[:, 0]).max().values)[::-1]
                allowed = int(np.floor(b * (cut - start) / DAY + 1e-9))            # every hour with a warning is one notification
                limits = np.unique(top)
                fits = limits[[(top >= v).sum() <= allowed for v in limits]]
                g = x[x[:, 2] >= fits[0]] if len(fits) else x[:0]
                if len(g):
                    g = g[np.lexsort((g[:, 1], g[:, 0]))]
                    t = base + 3600 * g[:, 0]
                    c[model] = t, g[:, 0].astype("int64") - hours[0], poisson_mean(t, L, N), w1, NOTHING, 0., rack[g[:, 1].astype("int64")]
            sets[f"{seed}|{b:g}"] = c, L

assert not RACKS or np.isin(np.flatnonzero(np.diff(pools[1]) < 0) + 1, pools[2]).all(), "units of one moment are in the order of the racks"
theirs = pd.read_csv(f"{RESULTS}/replay/real_{FAMILY}_{MODE}.csv").set_index("cand" if RULES else ["set", "cand"])
print(FAMILY, "choices", len(sets), "candidates", len(c) if RULES else sum(len(c) for c, _ in sets.values()), "first program", len(theirs), "| prepared in", round(time.time() - began), "s", flush=True)
result, detail, number, done = {s: [] for s in ("events", "jobs", "test 1", "tests 1 and 2")}, [], 0, {}
for choice, (c, l) in sets.items():
    wrong = {s: np.zeros(R, bool) for s in result}
    for name, (t, at, mean, w1, w2, mean_events, group) in c.items():
        number += 1
        assert (pools[3][at] > pools[2][at]).all(), "every warning has scored units"
        if RACKS:
            o = np.lexsort((t, group, at))
            t, at, group = t[o], at[o], group[o]
        else:
            group = group[:0]
        new = not RULES or name not in done                                        # a rule competes at several budgets with the same draws
        if new:
            done[name] = replays(R, 100_000 * number, t, at, group, *pools, units, in_a_window(t, w1), w1, in_a_window(t, w2), w2)
        n, e = done[name]
        p, first = p_value(n, mean), theirs.loc[name if RULES else (choice, name)]
        assert len(t) == first.alerts and abs(mean - first.lam) < 1e-6 * max(1, mean), (choice, name, len(t), first.alerts, mean, first.lam)
        if new:
            detail.append(dict(choice=choice, candidate=name, warnings=len(t), expected=mean, random_hits=n.mean(), first=first.random_hits, se=n.std() / R ** .5, events=e.mean(), first_events=first.random_events))
        wrong["events"] |= p_value(e, mean_events) < .05
        wrong["jobs"] |= p < .05
        pass1 = p < .05 / len(c)
        wrong["test 1"] |= pass1
        if account:
            for r in np.flatnonzero(pass1):
                u = np.empty(len(t), "int64")
                if RACKS:
                    draw_racks(100_000 * number + r, t, at, group, *pools, np.full(units, -1e18), u)
                else:
                    draw(100_000 * number + r, t, at, pools[0], *pools[2:], np.full(units, -1e18), u)
                spent, y = account(t, u, l, INTERVAL.get(int(choice[:3]), 0))
                wrong["tests 1 and 2"][r] |= len(y) > 0 and gamma.ppf(.05, y.sum() ** 2 / (y ** 2).sum(), scale=(y ** 2).sum() / y.sum()) > spent
    for s in result:
        result[s].append(wrong[s])
D, F = pd.DataFrame(detail), pd.read_csv(f"{RESULTS}/replay/false_{FAMILY}_{MODE}.csv").set_index("standard")
out = []
for s, v in result.items():
    if s in F.index and (s != "tests 1 and 2" or account):
        v = np.array(v)
        for what, mine, col in (("share of the choices with a random deployment", v.mean(), "per_choice"), ("the same in the worst choice", v.mean(1).max(), "worst"), ("at least one wrong choice", v.any(0).mean(), "any_choice")):
            out.append(dict(family=FAMILY, racks=RACKS, rule="first program" if RULE else "", choices=len(v), candidates=len(D), draws=R, quantity=f"{s}: {what}", second=mine, first=F.loc[s, col]))
out.append(dict(family=FAMILY, racks=RACKS, rule="first program" if RULE else "", choices=len(sets), candidates=len(D), draws=R, quantity="incidents reached by random warnings divided by the Poisson mean", second=D.random_hits.sum() / D.expected.sum(), first=theirs.random_hits.sum() / theirs.lam.sum()))
O = pd.DataFrame(out)
O.to_csv(OUT, index=False)
print(O.drop(columns=["family", "racks", "rule", "choices", "candidates", "draws"]).round(4).to_string())
k = D[D.se > 0]
print("random hits, difference in standard errors, quantiles:", ((k.random_hits - k["first"]) / (k.se * 2 ** .5)).quantile([0, .05, .5, .95, 1]).round(2).tolist(), "| done in", round(time.time() - began), "s")
