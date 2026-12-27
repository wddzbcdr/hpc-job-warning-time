"""Addendum AA: do the warnings that event counting deploys on Marconi100 save work because of their times?

Every deployment is replayed in its test block with all its warnings moved by one random time around the block (at least
three days away from no shift); the nodes stay the same. The records have gaps, and a warning can only come while there are
data. The time of a block is therefore the row of its 15-minute slots with data (addendum AE), and a shift is a number of such
slots. The jobs at the moved warnings are looked up again, and the account is the one of the tests: same losses, same interval,
same checkpoint. The i-th shifts of all blocks are added.
usage: ag1_time_shift.py TABLES FINAL_DIR OUT_DIR [shifts, default 1000]      (PROCESSES: seeds side by side)"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "toolkit"
sys.path[:0] = [str(KIT), str(KIT / "examples")]
import jobclock as jc
import numpy as np
import pandas as pd
import systems

T, FINAL, OUT = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
THREE_DAYS = 3 * 96
read = lambda name: pd.read_parquet(f"{T}/marconi100_{name}.parquet")
blocks, jobs, lost = read("blocks").set_index("block"), read("jobs"), read("losses")
index, cost = jc.JobIndex(read("job_rows")), systems.checkpoint("marconi100")
known, used = lost.sort_values("S").drop_duplicates("job"), lost[lost.m > 0]
hours = {f: systems.interval(jobs, known, blocks.start[f], cost) for f in range(153, 159)}
print("interval in hours by block", {f: v / 60 for f, v in hours.items()})
slots = {b: np.sort(g.t.values) for b, g in read("slots").groupby("block")}


def replay(seed):
    rows, draws = [], []
    A = read(f"alerts_seed{seed}")
    C = pd.read_csv(f"{FINAL}/m100_choice_seed{seed}_partner.csv").query("standard == 'events' and pick != 'none'")
    rng = {f: np.random.default_rng([20261226, f]) for f in range(153, 159)}           # the same shifts for all budgets of a block
    move = {f: THREE_DAYS + (rng[f].random(N) * (len(slots[f]) - 2 * THREE_DAYS + 1)).astype(int) for f in rng}
    for c in C.itertuples():
        g = A[(A["set"] == c.pick) & (A.budget == c.budget) & (A.fold == c.fold) & (A.part == "t")][["t", "unit"]]
        now, grid = used[used.block == c.fold], slots[c.fold]
        place = np.searchsorted(grid, g.t.values)
        assert (grid[place] == g.t.values).all()
        n, spent, saved = jc.bill(index.at(g), now, cost, hours[c.fold])
        assert abs(spent - c.spent) < 1e-6 * max(c.spent, 1) and abs(saved.sum() - c.saved) < 1e-6 * max(c.saved, 1), (seed, c)
        rows.append(dict(seed=seed, budget=c.budget, block=c.fold, pick=c.pick, warnings=len(g), times=g.t.nunique(), checkpoints=n, spent=spent, saved=saved.sum()))
        for i, s in enumerate(move[c.fold]):
            k, e, v = jc.bill(index.at(g.assign(t=grid[(place + s) % len(grid)])), now, cost, hours[c.fold])
            draws.append((seed, c.budget, c.fold, i, k, e, v.sum()))
    print("seed", seed, "done", flush=True)
    return rows, draws


with ProcessPoolExecutor(int(os.environ.get("PROCESSES", 1))) as pool:
    parts = list(pool.map(replay, range(3)))
rows, draws = (sum((p[i] for p in parts), []) for i in (0, 1))
R, D = pd.DataFrame(rows), pd.DataFrame(draws, columns=["seed", "budget", "block", "shift", "checkpoints", "spent", "saved"])
R.to_csv(f"{OUT}/time_shift_real.csv", index=False)
D.to_parquet(f"{OUT}/time_shift_draws.parquet")
out = []
for (seed, b), r in R.groupby(["seed", "budget"]):
    d = D[(D.seed == seed) & (D.budget == b)].groupby("shift")[["spent", "saved"]].sum()
    net, real = d.saved - d.spent, r.saved.sum() - r.spent.sum()
    out.append(dict(seed=seed, budget=b, deployments=len(r), spent=r.spent.sum(), saved=r.saved.sum(), net=real, shifted_spent=d.spent.mean(), shifted_saved=d.saved.mean(),
                    shifted_net=net.mean(), shifted_q50=net.quantile(.5), shifted_q95=net.quantile(.95), positive=(net > 0).mean(), p=(1 + (net >= real).sum()) / (1 + len(net))))
S = pd.DataFrame(out)
S.to_csv(f"{OUT}/time_shift.csv", index=False)
print(S.round(3).to_string(index=False))

# where the savings at one notification per day come from
J = read("job_rows")
for seed in range(3):
    A = read(f"alerts_seed{seed}")
    for c in R[(R.seed == seed) & (R.budget == 1)].itertuples():
        g = A[(A["set"] == c.pick) & (A.budget == 1) & (A.fold == c.block) & (A.part == "t")][["t", "unit"]]
        now = used[used.block == c.block].sort_values("S").drop_duplicates("job").set_index("job")
        at = index.at(g)
        minutes = np.asarray(cost(now.nodes.values.astype(float)), float)
        x = at[at.job.isin(now.index)].join(now[["S", "a", "inc"]].assign(need=minutes * 60), on="job")
        x = x[x.t + x.need <= x.S].sort_values("t").groupby("job").tail(1)
        for inc, q in x.assign(h=(x.t - x.a) / 3600 * x.nodes, ahead=(x.S - x.t) / 3600).groupby("inc"):
            t = q.t.max()
            running = J[(J.a <= t) & (J.e > t)].job.unique()
            same = at[(at.t > t - 3600) & (at.t <= t)].job.unique()
            print("seed", seed, "block", c.block, c.pick, "incident", inc, "jobs", len(q), "nodes", q.nodes.sum(), "node-hours up to the warning", round(q.h.sum()),
                  "hours before the loss", round(q.ahead.min(), 1), "to", round(q.ahead.max(), 1), "| share of running jobs warned within the hour", round(np.isin(running, same).mean(), 2))
