"""Addendum AH, step 5 (descriptive): where the later savings of GRAAFE come from, and what the same warnings save on random nodes.

Takes the test-block warnings of every choice in which test 1 deploys the networks trained again as the only candidate. Every
warning keeps its time and goes to a random one of the 846 labelled nodes, a different one for each warning of the same slot
(1,000 draws).  This is the comparison that code/ab5_replay.py makes for our own predictors.
usage: python3 aq7_graafe_random.py DATA_DIR CHOICES.csv OUT.csv [draws]
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "toolkit"), str(Path(__file__).resolve().parents[1] / "toolkit/examples")]
import jobclock as jc
import numpy as np
import pandas as pd
import systems

DATA, CHOICES, OUT = sys.argv[1:4]
R = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
read = lambda name, **k: pd.read_parquet(f"{DATA}/marconi100_{name}.parquet", **k)
rng, N, W, COST = np.random.default_rng(20261227), 846, jc.Window(), systems.checkpoint("marconi100", None, systems.SHARE)
A, blocks, jobs, lost = read("alerts_graafe"), read("blocks").set_index("block"), read("jobs"), read("losses")
known = lost.sort_values("S").drop_duplicates("job")
C = pd.read_csv(CHOICES, keep_default_na=False)
C = C[(C.standard == "test 1") & C.pick.isin(["G", "H"])]
placed = read("job_rows", columns=["job", "unit", "a", "e", "nodes"])
rows = []
for f, chosen in C.groupby("fold"):
    here = placed[(placed.e > blocks.start[f]) & (placed.a < blocks.stop[f])]
    index = jc.JobIndex(here) if hasattr(jc, "JobIndex") else jc.core.JobIndex(here)
    interval = systems.interval(jobs, known, blocks.start[f], COST)
    now = lost[(lost.m > 0) & (lost.block == f)]
    for c in chosen.itertuples():
        g = A[(A.set == c.pick) & (A.budget == c.budget) & (A.fold == f) & (A.part == "t")].sort_values("t")
        n, spent, saved = jc.bill(index.at(g), now, COST, interval, W)
        assert abs(spent - c.spent) < 1e-6 and abs(saved.sum() - c.saved) < 1e-6
        t, size = np.unique(g.t.values, return_counts=True)
        draws = []
        for _ in range(R):
            unit = np.concatenate([rng.choice(N, k, replace=False) for k in size]) if len(t) else np.array([], int)
            m, s, v = jc.bill(index.at(pd.DataFrame(dict(t=np.repeat(t, size), unit=unit))), now, COST, interval, W)
            draws.append((s, v.sum()))
        d = np.array(draws)
        first = now.groupby("inc").S.min()
        gain = saved[saved > 0]
        rows.append(dict(fold=f, budget=c.budget, warnings=len(g), spent=spent, saved=saved.sum(), incidents_that_save=len(gain),
                         loss_of_the_first=str(pd.to_datetime(first[gain.index[0]], unit="s")) if len(gain) else "", random_spent=d[:, 0].mean(), random_saved=d[:, 1].mean(),
                         random_saves_as_much=(d[:, 1] >= saved.sum() - 1e-9).mean() if len(gain) else np.nan, draws=R))
T = pd.DataFrame(rows)
T.to_csv(OUT, index=False)
print(T.round(3).to_string())
