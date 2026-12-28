"""A second program for the comparison "which job, or when" (Section 3.6; supplement, table "What the scores of learned models know").

Written from the text of the paper, without the library and without the first program. It starts from the stored scores of the
learned models (one value for every unit, hour and training run) and the lists of lost jobs. "Which job" is computed here with
all other busy units, where the first program draws 300 at random, and the healthy jobs are drawn anew, so small differences are
expected.

usage: second_who_when.py mira|theta|stampede SCORES TABLES RESULTS OUT.csv
       SCORES: folder with the scores (Mira and Theta: <system>_full_<model>_<seed>.npy and <system>_in.npz; Stampede: m/score_*.npz)"""
import glob
import json
import math
import sys

import numpy as np
import pandas as pd

SYSTEM, SCORES, TABLES, RESULTS, OUT = sys.argv[1:6]
DAY, CONTROLS, rng = 86400, 20, np.random.default_rng(20261227)
meta = json.load(open(f"{TABLES}/{SYSTEM}_meta.json"))
first = meta.get("start", meta["t0"] + 0.3 * (meta["t1"] - meta["t0"]))          # the models score from 30% of the period on
lost = pd.read_parquet(f"{TABLES}/{SYSTEM}_losses.parquet")


def share_below(x, others):
    """share of the finite values of `others` below x, ties count half"""
    others = others[np.isfinite(others)]
    return np.nan if not len(others) else (np.count_nonzero(others < x) + 0.5 * np.count_nonzero(others == x)) / len(others)


def rise(lead, score):
    """rows 15 to 90 minutes before the (real or pretended) loss against the rows of the same job 3 to 24 hours before it"""
    fine = np.isfinite(score)
    near, far = score[fine & (lead >= 15) & (lead <= 90)], score[fine & (lead >= 180) & (lead <= 1440)]
    return np.mean([share_below(x, far) for x in near]) if len(near) and len(far) >= 2 else np.nan


def incidents(t):
    order = np.argsort(t, kind="stable")
    out = np.empty(len(t), int)
    out[order] = np.cumsum(np.r_[0, np.diff(np.asarray(t)[order]) > 1800])
    return out


def healthy(jobs, loss):
    """up to 20 jobs that did not fail, from the same part of the period, at most twice or half as large, at least as old"""
    ok = jobs[(jobs.late == loss.late) & (jobs.run >= loss.run) & (jobs.nodes >= loss.nodes / 2) & (jobs.nodes <= loss.nodes * 2)]
    return ok.index.to_numpy() if len(ok) <= CONTROLS else rng.choice(ok.index.to_numpy(), CONTROLS, replace=False)


lost["incident"] = incidents(lost.S.to_numpy(float))
lost = lost[(lost.S >= first) & (lost.S < meta["t1"])].reset_index(drop=True)
lost["late"], lost["run"] = lost.S >= meta["cut"], lost.S - lost.a
rows = []

if SYSTEM == "stampede":
    samples = pd.read_parquet(f"{SCORES}/S_all.parquet", columns=["jid", "host", "a", "last", "nh", "st"])
    host_of = np.sort(samples.host.unique())
    jobs = samples[(samples.st.astype(str) != "NODE_FAIL") & (samples.a >= first)]
    jobs = jobs.groupby("jid").agg(a=("a", "first"), last=("last", "max"), nodes=("nh", "first")).reset_index()
    jobs["nodes"], jobs["run"], jobs["late"] = jobs.nodes.fillna(1).clip(lower=1), jobs["last"] - jobs.a, jobs.a >= meta["cut"]
    jobs = jobs[(jobs.run >= 7200) & (jobs.late | (jobs["last"] < meta["cut"]))].reset_index(drop=True)
    files = [np.load(f) for f in sorted(glob.glob(f"{SCORES}/m/score_*.npz"))]
    t, host, jid = (np.concatenate([z[k] for z in files]) for k in ("t", "host", "jid"))
    by_job = np.lexsort((t, host, jid))
    key_job = jid[by_job]
    by_slot = np.argsort(t // 1800, kind="stable")
    slot = (t // 1800)[by_slot]

    def rows_of(job, node=None):
        i = by_job[np.searchsorted(key_job, job, "left"):np.searchsorted(key_job, job, "right")]
        return i if node is None else i[host[i] == node]

    cases, matched = [], []
    for k, r in enumerate(lost.itertuples()):
        i = rows_of(r.job, host_of[int(r.unit)])
        i = i[t[i] >= r.a]
        cases.append((k, i, (r.S - t[i]) / 60))
        for c in healthy(jobs, r):
            j = rows_of(jobs.jid[c])
            if len(j):
                j = j[host[j] == rng.choice(np.unique(host[j]))]                  # one of its nodes
                matched.append((k, j, (jobs.a[c] + r.run - t[j]) / 60))
    neighbours = {}
    for k, i, lead in cases:
        for q in i[(lead >= 15) & (lead <= 90)]:
            b = by_slot[np.searchsorted(slot, t[q] // 1800, "left"):np.searchsorted(slot, t[q] // 1800, "right")]
            neighbours[q] = b[host[b] != host[q]]
    models, load = ("both", "job", "usage"), lambda model, seed: np.concatenate([z[f"{model}|{seed}"] for z in files])
    value = lambda s, i: s[i]
    others = lambda s, q: s[neighbours[q]]
else:
    z = np.load(f"{SCORES}/{SYSTEM}_in.npz")
    base, place, on = float(z["base"]), z["holder"], z["jat"]                     # on[hour, place]: the job that holds the place
    if SYSTEM == "theta":
        lost["unit"] = lost.unit // 4                                             # the models score blades of four nodes
    start, end, nodes = z["ja"] + base, z["je"] + base, z["jn"]
    hour0 = math.ceil((first - base) / 3600)
    failed = set(zip(np.round(lost.a), lost.nodes))
    good = [i for i in np.flatnonzero((start >= first) & (end - start >= 7200) & (end < meta["t1"]) & ((start >= meta["cut"]) | (end < meta["cut"])))
            if (round(start[i]), nodes[i]) not in failed]
    jobs = pd.DataFrame(dict(job=good, a=start[good], run=(end - start)[good], nodes=nodes[good]))
    jobs["late"] = jobs.a >= meta["cut"]

    def hours(a, S):
        """full hours of the job from 24 hours before the loss to the loss, as (row of the score table, minutes before the loss)"""
        h = np.arange(max(math.ceil((a - base) / 3600), hour0, math.floor((S - base) / 3600) - 25), math.floor((S - base) / 3600) + 1)
        return h - hour0, (S - base - 3600 * h) / 60

    cases, matched = [], []
    for k, r in enumerate(lost.itertuples()):
        h, lead = hours(r.a, r.S)
        cases.append((k, (h, int(r.unit)), lead))
        for c in healthy(jobs, r):
            now = min(math.ceil((jobs.a[c] - base) / 3600) + 1, len(on) - 1)
            held = np.flatnonzero(on[now] == jobs.job[c])
            if len(held):
                unit = int(rng.choice(np.flatnonzero(np.isin(place, held))))      # one of its units
                h, lead = hours(jobs.a[c], jobs.a[c] + r.run)
                matched.append((k, (h, unit), lead))
    models, load = ("both", "job", "hw"), lambda model, seed: np.load(f"{SCORES}/{SYSTEM}_full_{model}_{seed}.npy").astype(np.float32)
    value = lambda s, i: s[i[0], i[1]]
    others = None

for model in models:
    per_seed = []
    for seed in range(3):
        s = load(model, seed)
        who, when, same = np.full(len(lost), np.nan), np.full(len(lost), np.nan), {}
        for k, i, lead in cases:
            v = value(s, i)
            when[k] = rise(lead, v)
            near = np.flatnonzero((lead >= 15) & (lead <= 90) & np.isfinite(v))
            if len(near):
                if SYSTEM == "stampede":
                    who[k] = np.nanmean([share_below(v[q], others(s, i[q])) for q in near])       # a time without another scored unit is left out
                else:
                    who[k] = np.nanmean([share_below(v[q], np.delete(s[i[0][q]], i[1])) for q in near])
        for k, i, lead in matched:
            same.setdefault(k, []).append(rise(lead, value(s, i)))
        age = np.array([np.nanmean(same[k]) if k in same and np.isfinite(same[k]).any() else np.nan for k in range(len(lost))])
        per_seed.append(np.c_[who, when, age])
    d = pd.DataFrame(np.nanmean(np.stack(per_seed), axis=0), columns=["who", "when", "age"])
    d["excess"] = d.when - d.age
    for late, part in ((False, "selection"), (True, "later")):
        g = d[lost.late == late].groupby(lost.incident[lost.late == late])
        rows.append(dict(system=SYSTEM, model=model, period=part, **{c: g[c].mean().mean() for c in d}, **{f"n_{c}": int(g[c].mean().notna().sum()) for c in d}))
    print(SYSTEM, model, "done", flush=True)

mine = pd.DataFrame(rows).set_index(["system", "model", "period"])
theirs = pd.read_csv(f"{RESULTS}/learned/n4_excess.csv").rename(columns={"run": "system"}).set_index(["system", "model", "period"])
out = mine.join(theirs[["who", "when", "age", "excess", "n_who", "n_when", "n_age", "n_excess", "excess_lo", "excess_hi"]], rsuffix="_first").reset_index()
out.to_csv(OUT, index=False)
print(out.round(3).T.to_string())
