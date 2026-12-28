"""Second program for the warnings of the event standard moved in time (Section 4.3, Marconi100), written from the text of the paper. It uses neither the library nor the first program.

All warnings of a deployment move by one random time along the row of quarter hours with data of their block, at least three days away from no shift, and keep their nodes. Every job on a warned node then writes one more
checkpoint, at most one per job and hour. The cost is the size of the job times 1.6 minutes, the saving is the work between the last scheduled checkpoint and the last extra one that was finished before the loss.
With a shift of zero the program must give the stored account of the real warnings.
usage: second_shift.py TABLES FINAL_DIR OUT.csv [SHIFTS] [BUDGET]"""
import sys

import numpy as np
import pandas as pd

T, FINAL, OUT = sys.argv[1].rstrip("/") + "/marconi100_", sys.argv[2].rstrip("/") + "/", sys.argv[3]
SHIFTS, BUDGET = int(sys.argv[4]) if len(sys.argv) > 4 else 5000, float(sys.argv[5]) if len(sys.argv) > 5 else 1.
WRITE = 2 * .3 * 320 / 2                                                              # seconds: 30% of 320 GB, two copies, 2 GB/s
SCHEDULE = {153: 16 * 3600., 154: 16 * 3600.}                                         # best interval before each block; the others do best without periodic checkpoints
slots = pd.read_parquet(T + "slots.parquet").sort_values("t")
lost = pd.read_parquet(T + "losses.parquet")
lost = lost[lost.m > 0].sort_values("S").drop_duplicates("job")
rows = pd.read_parquet(T + "job_rows.parquet", columns=["job", "unit", "a", "e", "nodes"])


def account(job, t, size, lost_at, began, every):
    """job: numbers from 0 on, one entry per warning on a job; returns node-hours spent and saved"""
    o = np.lexsort((t, job))
    job, t = job[o], t[o]
    kept = []
    while len(job):                                                                   # the first warning of every job counts, the next one an hour later at the earliest
        first = np.r_[True, job[1:] != job[:-1]]
        kept.append((job[first], t[first]))
        free = np.repeat(t[first] + 3600, np.diff(np.r_[np.flatnonzero(first), len(job)]))
        job, t = job[t >= free], t[t >= free]
    if not kept:
        return 0., 0.
    job, t = np.concatenate([x for x, _ in kept]), np.concatenate([x for _, x in kept])
    spent = size[job].sum() * WRITE / 3600
    good = (t > began[job]) & (t + WRITE <= lost_at[job])                             # finished before the loss (jobs that were not lost have no loss time)
    job, t = job[good], t[good]
    if not len(job):
        return spent, 0.
    last = np.full(len(size), -np.inf)
    np.maximum.at(last, job, t)
    j = np.flatnonzero(np.isfinite(last))
    planned = np.maximum(np.floor((lost_at[j] - WRITE - began[j]) / every), 0) * every if every else 0
    return spent, float((size[j] * np.maximum(last[j] - began[j] - planned, 0)).sum() / 3600)


out = []
for seed in range(3):
    alerts, choice = pd.read_parquet(f"{T}alerts_seed{seed}.parquet"), pd.read_csv(f"{FINAL}m100_choice_seed{seed}_partner.csv")
    choice = choice[(choice.standard == "events") & (choice.budget == BUDGET) & (choice.pick != "none")]
    rng, total, real, stored = np.random.default_rng([31, seed]), np.zeros((SHIFTS, 2)), np.zeros(2), choice[["spent", "saved"]].sum().values
    for c in choice.itertuples():
        w = alerts[(alerts.fold == c.fold) & (alerts.part == "t") & (alerts.budget == BUDGET) & (alerts["set"] == c.pick)][["unit", "t"]].drop_duplicates()
        now = slots.t[slots.block == c.fold].values
        n, at = len(now), np.searchsorted(now, w.t.values)
        assert (now[at] == w.t.values).all()
        units, u = np.unique(w.unit.values, return_inverse=True)
        r = rows[rows.unit.isin(units) & (rows.a <= now[-1]) & (rows.e > now[0])]
        jobs, j = np.unique(r.job.values, return_inverse=True)
        size, began = np.zeros(len(jobs)), np.zeros(len(jobs))
        size[j], began[j] = r.nodes.values, r.a.values
        lost_at = lost[lost.block == c.fold].set_index("job").S.reindex(jobs).fillna(-np.inf).values
        lo, hi = np.searchsorted(now, r.a.values, "left"), np.searchsorted(now, r.e.values, "left")            # quarter hours at which the job runs: start <= t < end
        k = hi - lo
        slot = np.repeat(lo - np.r_[0, np.cumsum(k)[:-1]], k) + np.arange(k.sum())
        key = np.repeat(np.searchsorted(units, r.unit.values), k) * n + slot
        o = np.argsort(key, kind="stable")
        key, who = key[o], np.repeat(j, k)[o].astype(np.int32)
        start = np.searchsorted(key, np.arange(len(units) * n + 1))
        every = SCHEDULE.get(c.fold)

        def moved(by):
            pos = (at + by) % n
            cell = u * n + pos
            count = start[cell + 1] - start[cell]
            i = np.repeat(start[cell] - np.r_[0, np.cumsum(count)[:-1]], count) + np.arange(count.sum())
            return np.array(account(who[i], np.repeat(now[pos], count), size, lost_at, began, every))

        real += moved(0)
        for i in range(SHIFTS):
            total[i] += moved(int(rng.integers(288, n - 288)))
    net, true = total[:, 1] - total[:, 0], real[1] - real[0]
    out.append(dict(seed=seed, budget=BUDGET, deployments=len(choice), spent=real[0], saved=real[1], stored_spent=stored[0], stored_saved=stored[1], net=true, shifts=SHIFTS, shifted_spent=total[:, 0].mean(), shifted_saved=total[:, 1].mean(),
                    shifted_net=net.mean(), standard_error=net.std() / SHIFTS ** .5, at_least_as_good=int((net >= true).sum()), p=(1 + (net >= true).sum()) / (1 + SHIFTS)))
    print(", ".join(f"{k} {float(v):.5g}" for k, v in out[-1].items()), flush=True)
pd.DataFrame(out).to_csv(OUT, index=False)
