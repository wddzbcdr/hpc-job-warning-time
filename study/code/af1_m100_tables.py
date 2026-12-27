"""Addendum Z, step 1: the Marconi100 tables of lost jobs and of jobs at warnings, exact.

losses            jobs that the scheduler ended as NODE_FAIL, one row per job and failing labelled node (main endpoint)
lost_node_jobs    every job on a node that fell silent and rebooted, whatever its recorded state (robustness only)
alert_jobs_seed*  every job that runs on the node at a warning
usage: af1_m100_tables.py OUT_DIR   (reads the job files, the list of NODE_FAIL jobs and the exported warnings in /tmp/work)"""
import glob
import sys

sys.path[:0] = ["/mnt/project-files/paper2/toolkit"]
import jobclock as jc
import numpy as np
import pandas as pd

OUT, D = sys.argv[1], "/tmp/work/"
say = lambda *x: print(*x, flush=True)
nodes = np.load("/tmp/pkg/repo/results/cache_main.npz")["nodes"].astype(int)
row = pd.Series(np.arange(len(nodes)), nodes)

# job rows: one per job and labelled node; a job is a job number and a start time
J = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "nn", "state"]) for f in sorted(glob.glob(D + "jobs_2[0-2]-*.parquet"))])
J["state"] = J.state.astype("category")
J = J.drop_duplicates(["job", "node", "a", "e"])
J = J[J.node.isin(nodes) & (J.nn > 0) & (J.e > J.a)]
code, uniq = pd.factorize(pd.MultiIndex.from_arrays([J.job, J.a]))
J = J.assign(number=code, unit=row[J.node.values].values.astype("i4"), nodes=J.nn.astype("i4"))
old = pd.read_parquet(D + "x3_job_rows.parquet")
assert (old.job.values == J.number.values).all() and (old.unit.values == J.unit.values).all() and (old.e.values == J.e.values).all()
one = J.drop_duplicates("number").set_index("number")
held = J.groupby("number").unit.nunique()
blocks = pd.read_parquet(D + "x1_blocks.parquet").set_index("block")
share = int(round(blocks.units.mean())) / J.unit.nunique()              # scorable units per labelled node
say("job rows", len(J), "jobs", len(one))

# main list
b = pd.read_parquet(D + "s3_base.parquet").set_index("i")
F = pd.read_parquet(D + "s1_failing_nodes.parquet")[["i", "node", "sil"]]          # sil: last heartbeat of this node, minutes after the recorded end
assert not F.duplicated(["i", "node"]).any()
F = F[F.node.isin(nodes)].rename(columns={"i": "record"}).reset_index(drop=True)
r = b.loc[F.record]
number = uniq.get_indexer(pd.MultiIndex.from_arrays([r.job.values, r.a.values]))
assert (number >= 0).all()
F["job"], F["S"], F["unit"] = number, r.ref.values.astype(float), row[F.node.values].values
F["a"], F["E"], F["inc"], F["by_heartbeat"] = r.a.values, r.e.values, r.inc.values, r.S.notna().values
F["S_node"] = F.E + 60 * F.sil                                          # S of a job is the first of its silent nodes
assert ((F.S_node - F.S) >= -1)[F.S_node.notna()].all()
F["nodes"], F["state"] = one.nodes[number].values, one.state[number].astype(str).values
assert (F.state == "NODE_FAIL").all() and F.groupby("record").job.nunique().eq(1).all() and F.groupby("job").record.nunique().eq(1).all()
was = pd.read_parquet(D + "x1_job_losses.parquet").rename(columns={"job": "record", "S": "S_old"})
k = F.merge(was[["record", "unit", "S_old", "m", "block"]], on=["record", "unit"], how="left")
assert len(k) == len(F) == len(was) and k.m.notna().all() and (k.S_old == k.S).all()
F["m"], F["block"] = k.m.values.astype(int), k.block.values.astype(int)
F["units"] = held[number].values * share
F = F.sort_values(["S", "record", "unit"]).reset_index(drop=True)
F[["record", "job", "S", "unit", "a", "E", "nodes", "units", "inc", "m", "block", "by_heartbeat", "S_node"]].to_parquet(OUT + "/marconi100_losses.parquet")
t = F[(F.m > 0) & (F.block >= 153)]
say("losses: rows", len(F), "jobs", F.job.nunique(), "incidents", F.inc.nunique(), "| scored, later blocks: rows", len(t), "jobs", t.job.nunique(), "incidents", t.inc.nunique())

# every job on a node that fell silent and rebooted
B = pd.read_parquet(D + "x1_busy_losses.parquet")[["S", "unit", "m", "block"]].reset_index(drop=True)
B["inc"], B["event"] = jc.incidents(B.S.values, 30.0), np.arange(len(B))
j = J[["number", "unit", "a", "e", "nodes", "state"]].rename(columns={"number": "job", "e": "E"})
j = j[j.unit.isin(B.unit)]
x = B.merge(j, on="unit")
x = x[(x.a <= x.S) & (x.E > x.S - 120)].copy()                          # the rule of the first version: ran up to two minutes before the last heartbeat
x["state"], x["units"] = x.state.astype(str), held[x.job.values].values * share
none = B[~B.event.isin(x.event)]
x = x.sort_values(["S", "unit", "a"]).reset_index(drop=True)
x[["job", "S", "unit", "a", "E", "nodes", "units", "inc", "m", "block", "state", "event"]].to_parquet(OUT + "/marconi100_lost_node_jobs.parquet")
u = x.drop_duplicates("job")
say("lost node with a job: events", len(B), "without a job in the table", len(none), "| rows", len(x), "jobs", len(u), "incidents", x.inc.nunique(), "| states", u.state.value_counts().to_dict())
q = x[(x.m > 0) & (x.block >= 153)]
say("scored, later blocks: rows", len(q), "jobs", q.job.nunique(), "incidents", q.inc.nunique(), "states", q.drop_duplicates("job").state.value_counts().to_dict())
w = u.assign(h=(u.S - u.a) / 3600 * u.nodes)
say("node-hours before the loss by state", w.groupby("state").h.sum().round().to_dict(), "ended more than 60 min after the loss", ((u.E - u.S) > 3600).groupby(u.state).sum().to_dict())

# jobs at warnings
index = jc.JobIndex(old)
del J, j, old
for s in (0, 1, 2):
    a = pd.read_parquet(f"{D}x1_alerts_seed{s}.parquet")[["unit", "t"]].drop_duplicates()
    out = []
    for unit, g in a.groupby("unit"):
        out.append(index.at(g).assign(unit=unit))
    p = pd.concat(out)[["unit", "t", "job", "nodes"]].sort_values(["unit", "t", "job"]).reset_index(drop=True)
    before = pd.read_parquet(f"{D}x3_jobs_seed{s}.parquet")[["unit", "t", "job"]]
    c = p.merge(before, on=["unit", "t", "job"], how="left", indicator=True)
    say("seed", s, "warnings", len(a), "pairs", len(p), "before", len(before), "new", int((c._merge == "left_only").sum()))
    assert len(p) - len(before) == int((c._merge == "left_only").sum())
    p.to_parquet(f"{OUT}/marconi100_alert_jobs_seed{s}.parquet")
