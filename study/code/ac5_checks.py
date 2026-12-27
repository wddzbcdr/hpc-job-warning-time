"""Small numbers of the paper that no other script writes (addendum Y7, Y8).

time_run.csv   Marconi100: share of incidents whose jobs had run for x minutes, by the way in which the loss was dated
views.csv      Marconi100, five notifications per day: label changes caught, how many of them after the last heartbeat and after a confirmed stop,
               interrupted incidents warned; mean and range over the three seeds
usage: ac5_checks.py LEDGER_DIR VIEWS_DIR S8B.csv OUT_DIR"""
import sys

import numpy as np
import pandas as pd

ledger, views, s8b, out = sys.argv[1:5]
rng = np.random.default_rng(0)
J = pd.read_csv(f"{ledger}/marconi100_node_fail_jobs.csv")
J["heartbeat"] = J.loss_utc.notna()
rows = []
only = J.groupby("incident").heartbeat.transform("max") == 0
for name, g in (("all, loss or recorded end", J), ("jobs with a heartbeat", J[J.heartbeat]), ("incidents without any heartbeat, recorded end", J[only])):
    for x in (5, 15, 30, 60):
        v = (g.minutes_run_at_loss >= x).groupby(g.incident).mean().values
        b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
        rows.append(dict(sample=name, minutes=x, jobs=len(g), incidents=len(v), share=v.mean(), lo=np.quantile(b, .025), hi=np.quantile(b, .975)))
T = pd.DataFrame(rows)
T.to_csv(f"{out}/time_run.csv", index=False)
print(T.round(3).to_string(index=False))
a = pd.read_csv(f"{views}/s8c_dead_hits.csv")
b = pd.read_csv(s8b)
d = a.merge(b.drop(columns=["moments"]), on=["seed", "model", "budget", "lead"])
assert (d.hits == d.node_hits).all()
d = d[d.budget == 5]
g = d.groupby(["model", "lead"])
cols = ["hits", "node_exp", "moments", "dead_first", "confirmed_first", "dead_moments", "job_hits", "job_exp", "any_hits", "any_exp"]
V = pd.concat({"mean": g[cols].mean(), "min": g[cols].min(), "max": g[cols].max()}, axis=1)
V.columns = [f"{c}_{k}" for k, c in V.columns]
V["events"], V["job_incidents"] = g.node_n.first(), g.job_n.first()
V.reset_index().to_csv(f"{out}/views.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(V[[f"{c}_{k}" for c in ("hits", "moments", "dead_first", "confirmed_first", "any_hits", "job_hits") for k in ("mean", "min", "max")]].round(1).to_string())
print(V[["node_exp_mean", "any_exp_mean", "events", "job_incidents"]].round(2).to_string())
