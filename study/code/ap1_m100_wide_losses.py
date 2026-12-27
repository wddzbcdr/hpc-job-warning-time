"""Addendum AF, step 1: a wider list of lost jobs on Marconi100 for the endpoint "a warning on any node of the job".

The main list holds the jobs whose failing node has a public label, and a loss counts in the tests if that node was scored 15 to 90 minutes
before it. A warning on any other node of the job would help as much. This list therefore holds all NODE_FAIL jobs with at least one labelled
node, and a loss counts if any labelled node of the job was scored in that window while the job ran. The time of the loss, the incidents and the
job numbers are those of the main list; jobs without a dated loss keep the recorded end.
usage: ap1_m100_wide_losses.py TABLES OUT.parquet     (reads s3_base.parquet and the job files in /tmp/work, and the public cache of the replay)"""
import glob
import sys

import numpy as np
import pandas as pd

TABLES, OUT = sys.argv[1:3]
sys.path.insert(0, "/tmp/work/code")
from common import T, block, nodes, scor, t0

base = pd.read_parquet("/tmp/work/s3_base.parquet").set_index("i")
main = pd.read_parquet(f"{TABLES}/marconi100_losses.parquet")
rows = pd.read_parquet(f"{TABLES}/marconi100_job_rows.parquet")
blocks = pd.read_parquet(f"{TABLES}/marconi100_blocks.parquet")
share = int(round(blocks.units.mean())) / rows.unit.nunique()
S = base.S.where(base.S.notna(), base.e)
u = main.drop_duplicates("record").set_index("record")
assert (S.loc[u.index] - u.S).abs().max() < 1 and (base.inc.loc[u.index] == u.inc).all(), "same losses and incidents as in the main list"

more = base[~base.index.isin(main.record) & (base.lab_nodes > 0)]
row = pd.Series(np.arange(len(nodes)), nodes)
source = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e"], filters=[("job", "in", more.job.tolist())]) for f in sorted(glob.glob("/tmp/work/jobs_2[0-2]-*.parquet"))])
source = source[source.node.isin(nodes)].drop_duplicates()
near = rows[rows.a.isin(more.a)]
new = []
for i, x in more.iterrows():
    d = source[(source.job == x.job) & (source.a == x.a)]
    units = set(row[d.node])
    k = near[(near.a == x.a) & near.e.isin(d.e)].groupby("job").unit.agg(set)
    k = k[[u_ == units for u_ in k]].drop([j["job"] for j in new], errors="ignore")
    k = k[~k.index.isin(main.job)]                                      # jobs with the same nodes, start and end are interchangeable here
    assert len(units) == x.lab_nodes and len(k) >= 1, (i, x.lab_nodes, units, len(k))
    new.append(dict(record=i, job=int(k.index[0]), S=float(S[i]), a=x.a, E=x.e, nodes=int(x.nn), inc=x.inc))
wide = pd.concat([u.reset_index()[["record", "job", "S", "a", "E", "nodes", "inc"]], pd.DataFrame(new)], ignore_index=True)
held = rows[rows.job.isin(wide.job)].groupby("job").unit.unique()
assert wide.job.is_unique and wide.job.isin(held.index).all()

m, b, first = [], [], []
for x in wide.itertuples():
    lo, hi = max(x.S - 5400, x.a), x.S - 900                            # slots end at (k + t0 + 1) * 900 seconds
    k = np.arange(max(int(np.ceil(lo / 900)) - t0 - 1, 0), min(int(np.floor(hi / 900)) - t0, T))
    ok = scor[held[x.job]][:, k] & np.isin(block[k], blocks.block)[None, :] if len(k) else np.zeros((1, 0), bool)
    m.append(int(ok.sum())); b.append(int(block[k[ok.any(0)]].max()) if ok.any() else -1); first.append(int(held[x.job][0]))
wide["m"], wide["block"], wide["unit"], wide["units"] = m, b, first, [len(held[j]) * share for j in wide.job]
wide["in_main_list"] = wide.record.isin(main.record)
old = main.groupby("record").agg(m=("m", "max"), block=("block", "max"))
wide["failing_node_scored"] = wide.record.map(old.m).fillna(0) > 0
wide = wide.sort_values(["S", "record"]).reset_index(drop=True)
wide.to_parquet(OUT)
for name, d in (("main list, failing node scored", wide[wide.failing_node_scored]), ("wide list, any node scored", wide[wide.m > 0])):
    print(name, "| all blocks: jobs", len(d), "incidents", d.inc.nunique(), end=" ")
    d = d[(d.block.where(d.m > 0, d.record.map(old.block)) >= 153)]
    print("| blocks 153 to 158: jobs", len(d), "incidents", d.inc.nunique())
assert (wide.m[wide.failing_node_scored] > 0).all(), "a scored failing node is a scored node"
h = wide.nodes * np.maximum(wide.S - wide.a, 0) / 3600
print("jobs", len(wide), "node-hours before the loss", round(h.sum()), "| main list", int(wide.in_main_list.sum()), round(h[wide.in_main_list].sum()))
