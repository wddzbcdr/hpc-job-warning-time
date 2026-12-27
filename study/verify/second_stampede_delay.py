"""The delay of the recorded end on Stampede a second time, with a finer grid and another kernel than the first program (code/j2_deconv.py).

The recorded end minus the time of the last sample is the delay plus the age of the last sample at the loss (uniform between 0 and 10 minutes, one sample every
10 minutes) plus the seconds that the archive cuts from the sample time (uniform between 0 and 1 minute). The distribution of the delay is the one with the
largest likelihood on a grid of half minutes; incidents are the units.

usage: second_stampede_delay.py RESULTS OUT.csv"""
import sys

import numpy as np
import pandas as pd

RESULTS, OUT = sys.argv[1:3]
j = pd.read_csv(f"{RESULTS}/ledger/stampede_jobs.csv", parse_dates=["recorded_end_utc", "earliest_last_sample_utc", "latest_last_sample_utc"])
j = j[j.in_clock_sample.astype(str) == "True"]
both = pd.concat([j.assign(last=j.earliest_last_sample_utc), j[j.hosts_with_samples > 1].assign(last=j.latest_last_sample_utc)])      # a restarted job can have samples of two nodes
gap = (both.recorded_end_utc - both["last"]).dt.total_seconds() / 60
D = gap.groupby(both.clock_incident).median().to_numpy()
print("jobs", len(j), "nodes", len(both), "incidents", len(D), "median of the gap", round(np.median(D), 2))


def density(x):
    """uniform(0, 10) plus uniform(0, 1)"""
    return np.clip(np.minimum(x, 11 - x), 0, 1) / 10


def estimate(d, step, rounds=4000):
    grid = np.unique(np.r_[np.arange(0, 30 + step, step), np.maximum(d[d > 30] - 5.5, 0)])
    K = density(d[:, None] - grid[None])
    K = K[K.sum(1) > 0]
    w = np.full(len(grid), 1 / len(grid))
    for _ in range(rounds):
        p = K * w
        w = (p / p.sum(1, keepdims=True)).mean(0)
    return grid, w


def shares(d, step, rounds=4000):
    g, w = estimate(d, step, rounds)
    return {"median": g[np.searchsorted(np.cumsum(w), 0.5)], **{f"at least {x} min": w[g >= x - 1e-9].sum() for x in (1, 3, 4, 5, 6, 10, 15, 30)}}


rng, out = np.random.default_rng(3), []
for step in (0.5, 1.0):
    s = shares(D, step)
    boot = pd.DataFrame([shares(rng.choice(D, len(D)), step, 1500) for _ in range(100)])
    for k, v in s.items():
        out.append(dict(step=step, quantity=k, value=v, low=boot[k].quantile(0.025), high=boot[k].quantile(0.975)))
T = pd.DataFrame(out)
T.to_csv(OUT, index=False)
print(T.round(3).to_string())
