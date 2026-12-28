"""Addendum AH, step 3: the released GRAAFE network under both tests on the data that set its thresholds, and a summary of all choices.

The network has no earlier data of its own on which a choice could be made (the authors trained it up to block 156 or 157), so
this gives it every advantage: thresholds that fill each budget on blocks 157 and 158, and the tests on the same blocks.
  released_tests.csv   one row per set (R: scores as they are, S: percentiles within the rack, Q: as R, without the racks whose released file
                       is a copy of another one), budget and useful window: 15 to 90 minutes
                       before the loss as for all predictors, and 15 minutes to 6 hours, the horizon for which the network was trained
  choice_summary.csv   what each standard deploys when GRAAFE trained again competes alone or with our three predictors, sums over blocks and budgets
usage: python3 aq3_graafe_tests.py DATA_DIR CHOICE_DIR OUT_DIR     (DATA_DIR: the Marconi100 tables, CHOICE_DIR: output of toolkit/examples/m100.py)
"""
import glob
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "toolkit"), str(Path(__file__).resolve().parents[1] / "toolkit/examples")]
import jobclock as jc
import numpy as np
import pandas as pd
import systems

DATA, CHOICE, OUT = sys.argv[1:4]
read = lambda name: pd.read_parquet(f"{DATA}/marconi100_{name}.parquet")
W, COST = jc.Window(), systems.checkpoint("marconi100", None, systems.SHARE)
A, at, blocks, jobs, lost, event = read("alerts_graafe"), read("alert_jobs_graafe"), read("blocks").set_index("block"), read("jobs"), read("losses"), read("events")
interval = systems.interval(jobs, lost.sort_values("S").drop_duplicates("job"), blocks.start[157], COST)
units = int(round(blocks.units.mean()))
here = lost[(lost.m > 0) & lost.block.isin([157, 158])]
seen = lost[(lost.m > 0) & (lost.S < blocks.start[157])]
typical = jc.break_even(seen.drop_duplicates("job"), jobs[jobs.a < blocks.start[157]], COST, W, safe_every=interval)["benefit"]
labels = event[(event.m > 0) & event.block.isin([157, 158])].rename(columns={"t": "S"}).assign(a=np.nan)
rows = []
for early, (name, budget), g in [(x, *y) for x in (90, 360) for y in A[A.set.isin(["R", "S", "Q"])].groupby(["set", "budget"])]:
    aj = at.merge(g[["unit", "t"]].drop_duplicates(), on=["unit", "t"])[["t", "job", "nodes"]]
    s = jc.score({name: g}, here, units, jc.Window(early=early), checkpoint=COST, typical=typical, alert_jobs={name: aj}, interval=interval).iloc[0]
    hit, p = jc.caught(g, labels, units, jc.Window(early=early, late=30), need_job=False)
    rows.append(dict(set=name, early=early, budget=budget, warnings=len(g), notifications=int(s.notifications), per_day=s.notifications / blocks.days[[157, 158]].sum(),
                     labels_caught=int(hit.sum()), labels_expected=p.sum(), labels=len(labels), incidents_warned=int(s.hits), expected=s.expected, p=s.p, incidents=here.inc.nunique(),
                     saved=s.saved, saved_low=s.saved_low, saved_high=s.saved_high, spent=s.spent, test_1=s.p < .05 and s.hits > 0, test_2=s.saved_low > s.spent))
T = pd.DataFrame(rows)
T["both"] = T.test_1 & T.test_2
T.to_csv(f"{OUT}/released_tests.csv", index=False)
print("interval before block 157, hours", interval / 60)
print(T.round(3).to_string())
rows = []
for f in sorted(glob.glob(f"{CHOICE}/m100_choice_seed*_graafe_*.csv")):
    seed, scale, rivals = re.search(r"seed(\d)_graafe_(\w+?)_(alone|with)\.csv", f).groups()
    d = pd.read_csv(f, keep_default_na=False)
    for std, g in d.groupby("standard", sort=False):
        rows.append(dict(scores=scale, competitors=rivals, seed=int(seed), standard=std, choices=len(g), deployed=int((g.pick != "none").sum()), graafe=int(g.pick.isin(["G", "H"]).sum()),
                         **g[["later", "expected", "saved", "spent"]].sum()))
S = pd.DataFrame(rows)
S.to_csv(f"{OUT}/choice_summary.csv", index=False)
print(S.round(2).to_string())
