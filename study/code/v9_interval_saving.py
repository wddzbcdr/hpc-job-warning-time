"""How sure is the saving of one fixed checkpoint interval?  Last 40% of the period, intervals as in v6_policies.py.
Saving: 1 - (node-hours for checkpoints + node-hours lost) / (node-hours lost without checkpoints).
95% intervals: the losses are drawn again by incident (checkpoints as they are), and as a check whole weeks with their jobs and losses.
usage: v9_interval_saving.py OUT.csv [repetitions]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
from settings import cost, data, hours
import jobclock as jc

OUT_FILE, REPEAT = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10000
WEEK = 7 * 86400
rng = np.random.default_rng(2712)
out = []
for system in ("marconi100", "stampede", "mira", "theta", "intrepid"):
    jobs, lost, since, cut = data(system)
    jobs = jobs[(jobs.e > jobs.a) & (jobs.nodes > 0) & (jobs.a >= cut)]
    lost = lost.sort_values("S", kind="stable").drop_duplicates("job")
    lost = lost[(lost.S > lost.a) & (lost.S >= cut)]
    when = (lost.E if system == "marconi100" else lost.S).values                          # Marconi100: recorded ends, which every lost job has
    for share in (.1, .3, 1.):
        minutes, every = cost(system, share), hours(system, share) * 60
        if not np.isfinite(every):
            out.append(dict(system=system, share=share, hours=np.inf, jobs=len(lost), incidents=len(np.unique(jc.incidents(when))), saving=0.))
            continue
        n, run = jobs.nodes.values.astype(float), (jobs.e - jobs.a).values / 60
        spent = np.maximum(np.ceil(run / every) - 1, 0) * np.asarray(minutes(n), float) / 60 * n
        m, at = lost.nodes.values.astype(float), (lost.S - lost.a).values / 60
        without = m * at / 60
        with_ = m * (at - np.floor(np.maximum(at - np.asarray(minutes(m), float), 0) / every) * every) / 60
        used, a, b = jc.schedule_cost(jobs, lost, minutes, every)
        assert np.isclose(a, spent.sum()) and np.isclose(b, with_.sum()) and np.isclose(jc.schedule_cost(jobs, lost, minutes)[2], without.sum())
        row = dict(system=system, share=share, hours=every / 60, jobs=len(lost), saving=1 - (spent.sum() + with_.sum()) / without.sum(), spent=100 * spent.sum() / used,
                   lost=100 * with_.sum() / used, without=100 * without.sum() / used)
        group = np.unique(jc.incidents(when), return_inverse=True)[1]
        k = group.max() + 1
        row["incidents"] = k
        by = np.stack([np.bincount(group, v, k) for v in (with_, without)])
        draw = rng.multinomial(k, np.full(k, 1 / k), REPEAT)
        some = 1 - (spent.sum() + draw @ by[0]) / (draw @ by[1])
        row["low"], row["high"], row["below_zero"] = np.quantile(some, .025), np.quantile(some, .975), (some <= 0).mean()
        week = lambda t: ((t - cut) // WEEK).astype(int)
        w = max(week(jobs.a.values).max(), week(lost.S.values).max()) + 1
        by = np.stack([np.bincount(week(jobs.a.values), spent, w), np.bincount(week(lost.S.values), with_, w), np.bincount(week(lost.S.values), without, w)])
        by = by[:, np.bincount(week(jobs.a.values), minlength=w) > 0]                      # weeks with data
        draw = rng.multinomial(by.shape[1], np.full(by.shape[1], 1 / by.shape[1]), REPEAT)
        some = 1 - (draw @ by[0] + draw @ by[1]) / (draw @ by[2])
        row["weeks"], row["low_weeks"], row["high_weeks"] = by.shape[1], np.nanquantile(some, .025), np.nanquantile(some, .975)
        top = np.sort(without)[::-1]
        row["largest_ten"] = top[:10].sum() / top.sum()
        out.append(row)
d = pd.DataFrame(out)
d.to_csv(OUT_FILE, index=False)
print(d.round(3).to_string())
