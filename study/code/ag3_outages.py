"""Addendum AA, part 3 (descriptive): the outages behind the savings of the event standard on Marconi100 at one notification per day.
usage: ag3_outages.py TABLES FINAL_DIR OUT_DIR      writes outages.csv, bursts.csv, saved.csv, busy_nodes.csv"""
import sys

from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "toolkit"
sys.path[:0] = [str(KIT), str(KIT / "examples")]
import jobclock as jc
import systems

import numpy as np
import pandas as pd

T, FINAL, OUT = sys.argv[1:4]
read = lambda name: pd.read_parquet(f"{T}/marconi100_{name}.parquet")
rows, lost = read("job_rows"), read("losses")
lost = lost[(lost.block >= 153) & (lost.S > lost.a)]
jobs = lost.sort_values("S").drop_duplicates("job").assign(work=lambda d: (d.S - d.a) * d.nodes / 3600)
inc = jobs.groupby("inc").agg(first=("S", "min"), last=("S", "max"), jobs=("job", "size"), work=("work", "sum")).join(lost.groupby("inc").unit.nunique().rename("nodes_lost"))
inc["share_of_lost_work"] = inc.work / inc.work.sum()
top = inc.sort_values("work", ascending=False).head(5).copy()
top["first"], top["last"] = pd.to_datetime(top["first"], unit="s"), pd.to_datetime(top["last"], unit="s")
top.to_csv(f"{OUT}/outages.csv")
print(top.to_string())

# bursts of warnings of the deployed models: a burst ends when no warning follows for three hours
out = []
for seed in range(3):
    alerts = read(f"alerts_seed{seed}")
    chosen = pd.read_csv(f"{FINAL}/m100_choice_seed{seed}_partner.csv").query("standard == 'events' and pick != 'none' and budget == 1")
    for c in chosen.itertuples():
        g = alerts[(alerts["set"] == c.pick) & (alerts.budget == 1) & (alerts.fold == c.fold) & (alerts.part == "t")].sort_values("t")
        for _, q in g.groupby((g.t.diff() > 3 * 3600).cumsum()):
            t = pd.Timestamp(q.t.min(), unit="s")
            after = inc["first"][inc["first"] > q.t.min()]
            out.append(dict(seed=seed, block=c.fold, pick=c.pick, begins=t, weekday=t.day_name(), hours=(q.t.max() - q.t.min()) / 3600, warnings=len(q), nodes=q.unit.nunique(),
                            next_incident=after.idxmin() if len(after) else -1, hours_to_it=(after.min() - q.t.min()) / 3600 if len(after) else np.nan))
B = pd.DataFrame(out)
B.to_csv(f"{OUT}/bursts.csv", index=False)
big = B[B.warnings >= 10]
print("bursts with 10 warnings or more, by block, model and weekday")
print(big.groupby(["block", "pick", "weekday"]).size().unstack(fill_value=0).to_string())
print(B[(B.next_incident.isin(top.index[:2])) & (B.hours_to_it < 12)].to_string())

# the last warning of every lost job that left time for a checkpoint
index, cost, out = jc.JobIndex(rows), systems.checkpoint("marconi100"), []
for seed in range(3):
    alerts = read(f"alerts_seed{seed}")
    for c in pd.read_csv(f"{FINAL}/m100_choice_seed{seed}_partner.csv").query("standard == 'events' and pick != 'none' and budget == 1").itertuples():
        at = index.at(alerts[(alerts["set"] == c.pick) & (alerts.budget == 1) & (alerts.fold == c.fold) & (alerts.part == "t")][["t", "unit"]])
        now = jobs[jobs.block == c.fold].set_index("job")
        x = at[at.job.isin(now.index)][["t", "job"]].join(now[["S", "a", "inc", "nodes"]], on="job")
        x = x[x.t + 60 * np.asarray(cost(x.nodes.values.astype(float)), float) <= x.S].sort_values("t").groupby("job").tail(1)
        for i, q in x.groupby("inc"):
            out.append(dict(seed=seed, block=c.fold, pick=c.pick, incident=i, jobs=len(q), work_before_the_warning=((q.t - q.a) * q.nodes).sum() / 3600, hours_ahead_min=(q.S - q.t).min() / 3600, hours_ahead_max=(q.S - q.t).max() / 3600))
V = pd.DataFrame(out)
V.to_csv(f"{OUT}/saved.csv", index=False)
print(V.round(1).to_string())

# nodes with a job in every hour of the two days
out = []
for day in ("2022-01-05", "2022-07-04"):
    for h in range(24):
        t = pd.Timestamp(day).timestamp() + 3600 * h
        out.append(dict(hour=pd.Timestamp(t, unit="s"), busy=rows.unit[(rows.a <= t) & (rows.e > t)].nunique()))
N = pd.DataFrame(out)
stop = pd.Timestamp("2022-07-04 18:00").timestamp()
again = pd.Timestamp(rows.a[rows.a > stop].min(), unit="s")
N["next_start_after_the_stop"] = again
N.to_csv(f"{OUT}/busy_nodes.csv", index=False)
print(N[N.hour >= "2022-07-04"].busy.tolist(), "next start", again)
