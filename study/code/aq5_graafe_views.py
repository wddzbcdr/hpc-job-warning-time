"""Addendum AH, step 4: the warnings of GRAAFE counted in the two ways of Table "views" (as s8b_node_vs_job.py and s8c_dead_hits.py).

For test blocks, every budget and a lead of 15 to 90 minutes: label changes caught and how many of these nodes had already stopped before the first
warning in the window (new boot time later, no completed job in between), and interrupted incidents warned in time on any node of the job.
usage: aq5_graafe_views.py DATA_DIR OUT.csv      (DATA_DIR: tables of the addendum with alerts_graafe; needs the heartbeat files in /tmp/work)
"""
import json
import sys

sys.path[:0] = ["/mnt/project-files/paper2/code", "/mnt/project-files/paper2/toolkit"]
import jobclock as jc
import numpy as np
import pandas as pd
from ai1_alive import Alive

DATA, OUT = sys.argv[1:3]
WORK = "/tmp/work/"
read = lambda name: pd.read_parquet(f"{DATA}/marconi100_{name}.parquet")
events, losses, blocks = read("events").rename(columns={"t": "S"}), read("losses"), read("blocks").set_index("block")
units, window = int(round(blocks.units.mean())), jc.Window()

# when had the node of a label change stopped?   (b7: last heartbeat S before the label L, lag in minutes)
stop = pd.read_parquet(WORK + "b7_event_loss.parquet")
alive = Alive("/tmp/work")
stop["dead"] = stop.S.notna() & (stop.lag <= 45) & stop.newboot & ~np.array([alive(n, s, l) for n, s, l in zip(stop.n, stop.S, stop.L)])
stop["unit"] = stop.n.map(dict(zip(*json.load(open(WORK + "n2u.json")))))
stop["L"] = stop.L.astype("int64")
events["L"] = events.S.astype("int64")
k = events.merge(stop[["unit", "L", "S", "dead"]].rename(columns={"S": "stopped"}), on=["unit", "L"], how="left")
assert len(k) == len(events)
events["stopped"] = np.where(k.dead.fillna(False).astype(bool), k.stopped, np.nan)
events = events[(events.m > 0) & (events.block >= 153)].assign(a=0.)
losses = losses[(losses.m > 0) & (losses.block >= 153)]

rows = []
for tag, sets in (("seed0", "ABC"), ("graafe", "GH")):                                # A, B, C: must repeat the published table
    A, at = read("alerts_" + tag), read("alert_jobs_" + tag)
    for (name, budget), g in A[(A.part == "t") & A.set.isin(list(sets))].groupby(["set", "budget"]):
        g = g[["unit", "t"]].drop_duplicates()
        hit, p = jc.caught(g, events, units, window, need_job=False)
        first = {u: np.sort(x.t.values) for u, x in g.groupby("unit")}
        dead = 0
        for u, l, s in events.loc[hit & events.stopped.notna().values, ["unit", "S", "stopped"]].itertuples(index=False):
            t = first[u]
            t = t[(t >= l - 5400) & (t <= l - 900)]
            dead += t[0] > s
        e = jc.evidence(g, losses, units, window, at.merge(g, on=["unit", "t"])[["t", "job", "nodes"]])
        rows.append(dict(set=name, budget=budget, warnings=len(g), labels=len(events), labels_caught=int(hit.sum()), labels_random=p.sum(), already_stopped=int(dead),
                         incidents=losses.inc.nunique(), incidents_warned=e["hits"], incidents_random=e["expected"]))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
print(R.round(2).to_string(index=False))
old = pd.read_csv("/mnt/project-files/paper2/results/views/s8c_dead_hits.csv").query("seed == 0 and lead == 15").set_index(["model", "budget"])
new = R[R.set.isin(list("ABC"))].set_index(["set", "budget"])
print("same as the published counts:", (old.hits.reindex(new.index) == new.labels_caught).all(), (old.confirmed_first.reindex(new.index) == new.already_stopped).all())
