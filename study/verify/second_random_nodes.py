"""Second program for one control on Marconi100 (Section 4.6): would the predictors that the event standard deploys have saved as much on random nodes? Written from the text of the paper, without the
library, the replay engine (code/replay_engine.py) or the first program (code/ab5_replay.py).

Every warning keeps its time. Its node is drawn at random from the nodes that were scored at that moment, without those that got a warning in the last 60 minutes of the same draw. The jobs on the drawn nodes
come from the job table. Each of them writes a checkpoint, at most one per hour. Saved: the work since the last scheduled checkpoint, if the job is lost later and the checkpoint was finished before.

usage: second_random_nodes.py TABLES RESULTS SCORED OUT.csv [DRAWS]
SCORED: folder with b4_seed0.npz ...: the array "key" holds node * T + slot for every score, where slot T0 + k ends at (T0 + k + 1) * 15 minutes; T and T0 are read from cache_main.npz in the same folder or from the
environment variable SLOTS (path of that file)"""
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

TABLES, RESULTS, SCORED, OUT = sys.argv[1:5]
DRAWS = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
WRITE, HOUR = 2 * .3 * 320 / 2, 3600.                                               # seconds for a checkpoint: 30% of 320 GB to the own disk and to a partner node at 2 GB/s
INTERVAL = {153: 16 * HOUR, 154: 16 * HOUR}                                         # best schedule before each block; none pays from block 155 on
read = lambda name: pd.read_parquet(f"{TABLES}/marconi100_{name}.parquet")
c = np.load(os.environ.get("SLOTS", f"{SCORED}/cache_main.npz"))
T, FIRST = int(c["T"]), int(c["t0"])

rows = read("job_rows").sort_values(["unit", "a"], kind="stable")
ju, ja, je, jj, jn = rows.unit.values.astype("int64"), rows.a.values.astype(float), rows.e.values.astype(float), rows.job.values.astype("int64"), rows.nodes.values.astype(float)
longest = float((je - ja).max())
edge = np.searchsorted(ju, np.arange(ju.max() + 2))
lost = read("losses")
lost = lost[lost.m > 0].sort_values("S")
JOBS = int(max(jj.max(), lost.job.max())) + 1


@njit
def one(t, unit, at, pool, start, stop, keep, rng, edge, ja, je, jj, jn, longest, S, A, N, inc, held, every, write, following, best, touched, hit, quiet):
    """one draw (or the real warnings, keep = True): checkpoints, node-hours spent, node-hours saved, incidents warned in time"""
    number = m = 0
    spent = 0.
    i = 0
    while i < len(t):
        k = i
        while k < len(t) and t[k] == t[i]:
            u = unit[k]
            if not keep:
                lo, hi = start[at[k]], stop[at[k]]
                for tries in range(100000):
                    u = pool[lo + int(rng.random() * (hi - lo))]
                    if quiet[u] <= t[k]:
                        break
                quiet[u] = t[k] + 3600
            q = np.searchsorted(ja[edge[u]:edge[u + 1]], t[k], side="right") + edge[u] - 1
            while q >= edge[u] and ja[q] >= t[k] - longest:                          # all jobs that run on this node now
                if je[q] > t[k]:
                    j = jj[q]
                    x = held[j]
                    if x >= 0 and max(S[x] - 5400, A[x]) <= t[k] <= S[x] - 900 and S[x] - 900 > max(S[x] - 5400, A[x]):
                        hit[inc[x]] = True
                    if t[k] >= following[j]:
                        following[j] = t[k] + 3600
                        touched[m] = j
                        m += 1
                        number += 1
                        spent += write / 3600 * jn[q]
                        if x >= 0 and t[k] > A[x] and t[k] + write <= S[x]:
                            best[x] = max(best[x], t[k])
                q -= 1
            k += 1
        i = k
    saved = 0.
    for x in range(len(S)):
        if best[x] > 0:
            planned = A[x] + (np.floor(max(S[x] - write - A[x], 0) / every) * every if every > 0 else 0.)
            saved += N[x] * max(best[x] - planned, 0) / 3600
            best[x] = 0
    for x in range(m):
        following[touched[x]] = 0
    n = hit.sum()
    hit[:] = False
    quiet[:] = 0
    return number, spent, saved, n


out, clock = [], time.time()
following, touched = np.zeros(JOBS), np.zeros(4_000_000, "int64")
for seed in (0, 1, 2):
    key = np.load(f"{SCORED}/b4_seed{seed}.npz")["key"]
    slot, node = key % T, key // T
    order = np.argsort(slot, kind="stable")
    slot, pool = slot[order], node[order].astype("int64")
    start = np.searchsorted(slot, np.arange(T + 1))
    del key, slot, node, order
    W, C = read(f"alerts_seed{seed}"), pd.read_csv(f"{RESULTS}/final4/m100_choice_seed{seed}_partner.csv")
    old = pd.read_csv(f"{RESULTS}/replay/later_m100_seed{seed}_free.csv").set_index(["standard", "choice"])
    for r in C[(C.standard == "events") & (C["pick"] != "none")].itertuples():
        w = W[(W["set"] == r.pick) & (W.budget == r.budget) & (W.fold == r.fold) & (W.part == "t")].sort_values(["t", "unit"])
        if not len(w):
            continue
        l = lost[lost.block == r.fold].drop_duplicates("job")
        held = np.full(JOBS, -1)
        held[l.job.values.astype("int64")] = np.arange(len(l))
        inc = pd.factorize(l.inc)[0]
        t, unit = w.t.values.astype(float), w.unit.values.astype("int64")
        at = np.rint(t / 900).astype("int64") - FIRST - 1                           # a warning at t comes from the slot that ends at t
        rng = np.random.default_rng(1000 * seed + 10 * r.fold + int(r.budget * 100))
        rest = (rng, edge, ja, je, jj, jn, longest, l.S.values.astype(float), l.a.values.astype(float), l.nodes.values.astype(float), inc, held, INTERVAL.get(r.fold, 0.), WRITE,
                following, np.zeros(len(l)), touched, np.zeros(max(inc.max() + 1, 1) if len(inc) else 1, bool), np.zeros(int(pool.max()) + 1))
        real = one(t, unit, at, pool, start[:-1], start[1:], True, *rest)
        x = np.array([one(t, unit, at, pool, start[:-1], start[1:], False, *rest) for _ in range(DRAWS)])
        o = old.loc[("events", f"{r.fold}|{r.budget:g}")]
        out.append(dict(seed=seed, block=r.fold, budget=r.budget, pick=r.pick, warnings=len(w), checkpoints=real[0], spent=real[1], saved=real[2], hits=real[3], random_spent=x[:, 1].mean(), random_saved=x[:, 2].mean(),
                        random_hits=x[:, 3].mean(), net=real[2] - real[1], random_net=(x[:, 2] - x[:, 1]).mean(), beaten=(x[:, 2] < real[2] - 1e-9).mean(), se_net=(x[:, 2] - x[:, 1]).std() / DRAWS ** .5,
                        first_spent=o.spent, first_saved=o.saved, first_hits=o.hits, first_random_net=o.random_net, first_random_hits=o.random_hits, first_random_spent=o.random_spent))
    print("seed", seed, len(out), "deployments", round(time.time() - clock), "s", flush=True)
R = pd.DataFrame(out)
R.to_csv(OUT, index=False)
print("real warnings: largest difference in checkpoints' cost, savings, incidents:", (R.spent - R.first_spent).abs().max(), (R.saved - R.first_saved).abs().max(), (R.hits - R.first_hits).abs().max())
g = R.groupby(["seed", "budget"])[["net", "random_net", "first_random_net", "hits", "random_hits", "first_random_hits"]].sum()
print(g.round(1).to_string())
print("all:", len(R), "deployments; incidents warned", int(R.hits.sum()), "random", round(R.random_hits.sum(), 2), "first program", round(R.first_random_hits.sum(), 2), "; share of random draws that save less, largest", R.beaten.max())
print("deviation of the random net in standard errors, quantiles", ((R.random_net - R.first_random_net) / (R.se_net * 2 ** .5)).replace([np.inf, -np.inf], np.nan).quantile([0, .1, .5, .9, 1]).round(2).tolist())
