"""Second program for the checkpoint intervals that are adapted to the risk of a job (Section 4.4), written from the frozen plan (addendum O). It uses neither the library nor the first programs.

A job may write a checkpoint at every full half hour. It writes one when the time since the last one, or since its start, has reached its interval sqrt(2 C / risk), but at least half an hour. The risk
per hour is that of its group: ten groups with the same number of node-hours, ordered by the score, with the interrupted nodes per node-hour of the selection period, made monotone. Before its first score a job has
the mean risk. The program goes from job to job; the first one (code/o1_risk_intervals.py) goes through the half hours of all jobs at once.

On Stampede the first program gives a job at a full half hour the mean of its scores in the half hour that begins there. The option `strict` uses only the scores of the half hours before, which are complete by then.
On Mira and Theta the scores are those at the full hour, so there is nothing to change.

usage: second_intervals.py stampede HOSTS.parquet SCORES TABLES RESULTS OUT.csv
       second_intervals.py mira|theta INPUTS TABLES RESULTS OUT.csv
HOSTS: one row per job and host of Stampede; SCORES: folder with score_YYYY-MM.npz (time, job and scores of every host sample)
INPUTS: folder with SYSTEM_in.npz (jobs, and the job in every place at every full hour) and SYSTEM_full_MODEL_SEED.npy (score of every unit at every full hour after the first 30% of the period)"""
import glob
import json
import sys

import numpy as np
import pandas as pd
from numba import njit

SYSTEM, INPUTS = sys.argv[1:3]
TABLES, RESULTS, OUT = sys.argv[-3:]
HALF, SHIFTS, NAMES = 1800, 12, ("usage", "job", "both")
meta = json.load(open(f"{TABLES}/{SYSTEM}_meta.json"))
cut = meta["cut"]
start = meta["start"] if SYSTEM == "stampede" else meta["t0"] + .3 * (meta["t1"] - meta["t0"])


def stampede():
    """jobs with their nodes and the time of their loss, and their scores"""
    h = pd.read_parquet(INPUTS, columns=["jid", "a", "e", "nh", "st", "last"])
    last = h.groupby("jid")["last"].max()
    job = h.drop_duplicates("jid").set_index("jid").sort_index()
    del h
    S = pd.read_parquet(f"{TABLES}/stampede_losses.parquet").groupby("job").S.min()
    failed = job.st.astype(str) == "NODE_FAIL"
    job["S"] = S.reindex(job.index).fillna(last.astype(float)).where(failed)
    job["lost"] = failed & (job.S > job.a)
    job = job[(job.e > job.a) & (job.a >= start)]

    # mean score of a job in every half hour, over its hosts and the three seeds
    parts = []
    for f in sorted(glob.glob(f"{sys.argv[3]}/score_2*.npz")):
        z = np.load(f)
        if not f.endswith(".t.npz"):
            d = pd.DataFrame({"jid": z["jid"], "half": z["t"].astype("int64") // HALF, **{m: sum(z[f"{m}|{s}"].astype(float) for s in range(3)) / 3 for m in NAMES}})
            parts.append(d[d.jid.isin(job.index)].groupby(["jid", "half"]).mean())
    return job.rename(columns={"nh": "n"})[["a", "e", "n", "S", "lost"]], pd.concat(parts).groupby(level=[0, 1]).mean().sort_index()


def alcf():
    z = np.load(f"{INPUTS}/{SYSTEM}_in.npz")
    base, held, place = float(z["base"]), z["jat"], z["holder"]
    job = pd.DataFrame(dict(a=z["ja"] + base, e=z["je"] + base, n=z["jn"]))
    lost, table = (pd.read_parquet(f"{TABLES}/{SYSTEM}_{x}.parquet") for x in ("losses", "jobs"))
    if len(table) == len(job):                                                      # Theta: same order as the table, so the job number is known
        assert (table.nodes.values == job.n.values).all() and np.abs(table.a.values - job.a.values).max() < 1
        job["S"] = lost.set_index("job").S.reindex(table.job.values).values
    else:                                                                           # Mira: start, end and size name one job each
        key = ["a", "e", "n"]
        seen = job.reset_index().merge(lost.rename(columns={"E": "e", "nodes": "n"})[key + ["S"]], on=key)
        assert len(seen) == len(lost) and seen["index"].is_unique
        job["S"] = pd.Series(seen.S.values, index=seen["index"].values).reindex(job.index)
    assert job.S.notna().sum() == len(lost)
    job["lost"] = job.S > job.a
    job = job[(job.e > job.a) & (job.a >= start) & (job.n > 0)]
    first, parts = int(np.ceil((start - base) / 3600)), []
    files = {m: [np.load(f"{INPUTS}/{SYSTEM}_full_{f}_{s}.npy", mmap_mode="r") for s in range(3)] for m, f in zip(NAMES, ("hw", "job", "both"))}
    hours = min(len(files["both"][0]), len(held) - first)
    for h in range(0, hours, 2000):
        k = slice(h, min(h + 2000, hours))
        who = held[first + k.start:first + k.stop][:, place]
        r, u = np.nonzero(who >= 0)
        d = pd.DataFrame({"jid": who[r, u], "half": (2 * (int(base) // 3600 + first + h + r)).astype("int64")})
        for m in NAMES:
            d[m] = np.nan_to_num(sum(x[k][r, u].astype(float) for x in files[m]) / 3, nan=-15.)
        parts.append(d[d.jid.isin(job.index)].groupby(["jid", "half"]).mean())
    return job, pd.concat(parts).groupby(level=[0, 1]).mean().sort_index()


job, score = stampede() if SYSTEM == "stampede" else alcf()
job = job.loc[np.unique(score.index.get_level_values(0))]
row = np.searchsorted(job.index.values, score.index.get_level_values(0).values)
half = score.index.get_level_values(1).values.astype("int64")
first_row = np.searchsorted(row, np.arange(len(job) + 1))
a, n, lost = job.a.values.astype(float), job.n.fillna(1).clip(lower=1).values.astype(float), job.lost.values
end = np.where(lost, job.S.values, job.e.values).astype(float)
memory, per_link, link, total = dict(stampede=(32, 1, 1, 150), mira=(16, 128, 4, 240), theta=(208, 1, 1, 172))[SYSTEM]      # GB per node, nodes per link, GB/s per link and in all
C = .3 * memory * n / np.minimum(link * np.ceil(n / per_link), total) / 3600        # hours for one checkpoint of 30% of the memory
k0, k1 = np.floor(a / HALF).astype("int64") + 1, np.ceil(end / HALF).astype("int64") - 1     # full half hours inside the job
early, late = end < cut, a >= cut
print("jobs", len(job), "lost before and after the cut", int((lost & early).sum()), int((lost & late).sum()), "scored half hours", len(score), flush=True)


@njit
def spans(first_row, half, k0, k1, shift):
    """number of half hours for which a score is the latest one, and the score that a job has at its last half hour (-1: none)"""
    cells, final = np.zeros(len(half)), np.full(len(k0), -1)
    for j in range(len(k0)):
        for i in range(first_row[j], first_row[j + 1]):
            lo = max(half[i] + shift, k0[j])
            hi = min(half[i + 1] + shift - 1, k1[j]) if i + 1 < first_row[j + 1] else k1[j]
            if hi >= lo:
                cells[i], final[j] = hi - lo + 1, i
    return cells, final


@njit
def walk(first_row, half, k0, k1, a, end, lost, C, group, risk, mean, fixed, shift, shifts):
    """checkpoints, hours lost and mean hours lost over failure times up to 5.5 hours earlier. group: of every score; fixed: one interval in hours, or 0"""
    number, gone, averaged, times = np.zeros(len(a)), np.zeros(len(a)), np.zeros(len(a)), np.zeros(2000)
    for j in range(len(a)):
        since, i, lam, m = a[j], first_row[j], mean, 0
        for k in range(k0[j], k1[j] + 1):
            while i < first_row[j + 1] and half[i] + shift <= k:
                lam, i = risk[group[i]], i + 1
            wait = fixed if fixed > 0 else max(np.sqrt(2 * C[j] / max(lam, 1e-12)), .5)
            if k * 1800. - since >= wait * 3600 - 1e-6:
                since = k * 1800.
                if lost[j]:
                    times[m % 2000] = since
                m += 1
        number[j] = m
        if lost[j]:
            gone[j] = (end[j] - since) / 3600
            total = cases = 0.
            for s in range(shifts):
                t = end[j] - 1800. * s
                if t > a[j]:
                    before = a[j]
                    for x in times[:min(m, 2000)]:
                        if x < t and x > before:
                            before = x
                    total, cases = total + (t - before) / 3600, cases + 1
            averaged[j] = total / cases
    return number, gone, averaged


def monotone(y, w):
    """weighted isotonic regression"""
    blocks = []
    for v, u in zip(y, w):
        blocks.append([v, u, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, u2, c2 = blocks.pop()
            v1, u1, c1 = blocks.pop()
            blocks.append([(v1 * u1 + v2 * u2) / (u1 + u2), u1 + u2, c1 + c2])
    return np.concatenate([[v] * c for v, u, c in blocks])


hours = np.maximum(k1 - k0 + 1, 0) * .5 * n                                         # node-hours at full half hours
mean = n[lost & early].sum() / hours[early].sum()
used = (end - a) / 3600 * n
incident = np.full(len(a), -1)
q = np.flatnonzero(lost)
q = q[np.argsort(end[q], kind="stable")]
incident[q] = np.cumsum(np.r_[0, np.diff(end[q]) > 1800])
rng, out = np.random.default_rng(7), []


def run(group, risk, fixed, shift):
    number, gone, averaged = walk(first_row, half, k0, k1, a, end, lost, C, group, risk, mean, fixed, shift, SHIFTS)
    return number * C * n, gone * n, averaged * n


none = (np.zeros(len(half), int), np.zeros(1))
single = {g: run(*none, float(g), 0) for g in (.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48)}
best = {kind: min(single, key=lambda g: (single[g][0] + single[g][kind])[early].sum()) for kind in (1, 2)}
print("best single interval on the selection period (hours), as it happened and averaged:", best[1], best[2], flush=True)
policies = {("single", g, ""): single[g] for g in {"stampede": (3, 6), "mira": (8, 12), "theta": (12, 16)}[SYSTEM]}
for name in NAMES:
    x = score[name].values
    for how, shift in (("first program", 0), ("strict", 1))[:2 if SYSTEM == "stampede" else 1]:
        cells, final = spans(first_row, half, k0, k1, shift)
        w = cells * .5 * n[row] * early[row]
        o = np.argsort(x, kind="stable")
        total = np.cumsum(w[o])
        edge = np.unique(x[o][np.searchsorted(total, total[-1] * np.arange(1, 10) / 10)])
        group = np.searchsorted(edge, x, "right")
        there = np.bincount(group, w, len(edge) + 1)
        f = final[lost & early]
        hit = np.bincount(group[f[f >= 0]], n[lost & early][f >= 0], len(edge) + 1)
        policies[name, 0, how] = run(group, monotone(hit / there, there), 0., shift)
for (name, g, how), (spent, gone, averaged) in policies.items():
    for part, m in (("selection", early), ("later", late)):
        for kind, x in ((1, gone), (2, averaged)):
            r = single[best[kind]]
            i = pd.factorize(incident[lost & m])[0]
            mine, other = np.bincount(i, x[lost & m]), np.bincount(i, r[kind][lost & m])
            draw = rng.integers(0, len(mine), (2000, len(mine)))
            some = 1 - (spent[m].sum() + mine[draw].sum(1)) / (r[0][m].sum() + other[draw].sum(1))
            out.append(dict(period=part, policy=f"single {g:g} h" if g else name, scores=how, loss="as it happened" if kind == 1 else "averaged", spent=100 * spent[m].sum() / used[m].sum(),
                            lost=100 * x[m].sum() / used[m].sum(), saving=1 - (spent[m].sum() + x[m].sum()) / (r[0][m].sum() + r[kind][m].sum()), low=np.quantile(some, .025), high=np.quantile(some, .975),
                            against=f"single {best[kind]:g} h", incidents=len(mine), lost_jobs=int((lost & m).sum())))
R = pd.DataFrame(out)
files = ("stampede/o1_stampede_0.3.csv", "stampede/o2_stampede.csv") if SYSTEM == "stampede" else (f"learned/o4_{SYSTEM}.csv", f"learned/o4_{SYSTEM}_averaged.csv")
one, two = (pd.read_csv(f"{RESULTS}/{f}").assign(loss=k) for f, k in zip(files, ("as it happened", "averaged")))
old = pd.concat([one, two])[["period", "policy", "loss", "spent", "lost", "saving", "lo", "hi"]].add_prefix("stored_").rename(columns={"stored_period": "period", "stored_policy": "policy", "stored_loss": "loss"})
R = R.merge(old, on=["period", "policy", "loss"], how="left")
R.to_csv(OUT, index=False)
same = R[(R.scores != "strict") & R.stored_spent.notna()]
print("rows compared", len(same), "largest difference: spent", (same.spent - same.stored_spent).abs().max(), "lost", (same.lost - same.stored_lost).abs().max(), "saving", (same.saving - same.stored_saving).abs().max())
print(R.round(4).to_string(index=False))
