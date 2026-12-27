"""Which interrupted jobs make up the later savings of the operator without tests (results/netop/u1_net.csv)? One row per job with a saving, for Mira and Marconi100.
A second file (saving_jobs_selection.csv) splits the savings in the selection period of the rules that this operator deploys on Mira.
Reads data/tables and results/netop/u1_net.csv only. usage: aj4_saving_jobs.py [OUTFILE]"""
import json
import os
import sys

import pandas as pd

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from settings import *
import jobclock as jc

D, W = TABLES, jc.Window()
table = lambda name: pd.read_parquet(D + name + ".parquet")
picks = pd.read_csv(RESULTS + "netop/u1_net.csv").query("standard == 'net' and saved > 1")
rows = []
for p in picks.itertuples():
    if p.system == "mira":
        m = json.load(open(D + "mira_meta.json"))
        a = table("mira_alerts")
        a = a[(a.rule == p.pick) & (a.t >= m["cut"]) & (a.t < m["t1"])]
        lost = table("mira_losses")
        lost = lost[(lost.S >= m["cut"]) & (lost.S < m["t1"])]
        jobs, every, price = a.loc[a.job >= 0, ["t", "job", "nodes", "unit"]], hours("mira"), cost("mira")
    elif p.system == "m100":
        a = table(f"marconi100_alerts_seed{p.seed}")
        a = a[(a["set"] == p.pick) & (a.budget == p.budget) & (a.fold == p.fold) & (a.part == "t")]
        jobs = table(f"marconi100_alert_jobs_seed{p.seed}").merge(a[["unit", "t"]].drop_duplicates(), on=["unit", "t"])[["t", "job", "nodes", "unit"]]
        lost = table("marconi100_losses").query("block == @p.fold")
        every, price = hours("m100", block=p.fold), cost("m100")
    else:
        continue
    lost = lost.copy()
    for job, x in lost[lost.job.isin(jobs.job)].groupby("job"):
        w = jobs[jobs.job == job]
        saved = jc.bill(w[["t", "job", "nodes"]], x.assign(inc=0), price, every * 60.0, W)[2].sum()
        if saved > 0:
            first = w.t[w.t < x.S.max()].min()
            rows.append(dict(system=p.system, seed=p.seed, block=p.fold, budget=p.budget, pick=p.pick, job=job, nodes=int(x.nodes.max()), lost_utc=pd.Timestamp(x.S.max(), unit="s").strftime("%Y-%m-%d %H:%M") if p.system == "m100" else "",   # the times of the Mira table have no date
                            
                             minutes_before_the_loss=(x.S.max() - first) / 60, warned_unit_failed=bool(set(w.unit) & set(x.unit)), saved=saved, saved_by_the_choice=p.saved))
rows = pd.DataFrame(rows)
target = sys.argv[1] if len(sys.argv) > 1 else OUT + "netop/saving_jobs.csv"
rows.to_csv(target, index=False)
print(rows.round(1).to_string(index=False))

# the same for the selection period on Mira: which jobs made the rules of this operator look good?
m, a, lost, parts = json.load(open(D + "mira_meta.json")), table("mira_alerts"), table("mira_losses"), []
lost = lost[(lost.S >= m["t0"]) & (lost.S < m["cut"])]
for rule in pd.read_csv(RESULTS + "netop/u1_net.csv").query("system == 'mira' and standard == 'net'").pick.unique():
    w = a[(a.rule == rule) & (a.t >= m["t0"]) & (a.t < m["cut"]) & (a.job >= 0)]
    for job, x in lost[lost.job.isin(w.job)].groupby("job"):
        saved = jc.bill(w.loc[w.job == job, ["t", "job", "nodes"]], x.assign(inc=0), cost("mira"), hours("mira") * 60.0, W)[2].sum()
        parts.append(dict(system="mira", pick=rule, job=job, nodes=int(x.nodes.max()), lost=pd.Timestamp("2013-01-01") + pd.Timedelta(seconds=round(x.S.max())), saved=saved))
parts = pd.DataFrame(parts)
parts["share"] = parts.saved / parts.groupby("pick").saved.transform("sum")
parts[parts.saved > 0].sort_values(["pick", "saved"], ascending=[True, False]).to_csv(target.replace("saving_jobs", "saving_jobs_selection"), index=False)
print(parts[parts.saved > 0].round({"saved": 1, "share": 2}).to_string(index=False))
