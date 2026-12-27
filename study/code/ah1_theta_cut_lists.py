"""Theta: the public job table cuts the list of nodes of a job after 2,048 characters. What if the nodes that are missing held the jobs that they can have held?

Lists are in ascending order, so the missing nodes of a job have numbers above its last listed node. The last entry of a cut list can itself be cut
("3520-35" or "35" for 3520-3529) and is not used. A warning or a failure on a node that no job lists
is given to a job with a cut list if that job was running and the node lies above its last listed node. With several candidates a warning goes to the job
with the most missing nodes, a failure to the job whose record ended first after it. This is the largest effect that the cut lists can have.
usage: ah1_theta_cut_lists.py TABLES OUT_TABLES OUT.csv   (reads the public job table in the reduced form of t3_load.py)"""
import shutil
import sys

import numpy as np
import pandas as pd

T, O, CSV = sys.argv[1:4]
raw = pd.read_parquet("/tmp/alcf/red/theta_jobs.parquet")
J = pd.read_parquet(T + "/theta_jobs.parquet")
assert len(raw) == len(J) and (raw.a.values == J.a.values).all() and (raw.NODES_USED.values == J.nodes.values).all()


def listed(s):
    n, last = 0, -1
    for p in str(s).split(",")[:-1]:
        a = [int(k) for k in p.split("-")]
        assert a[-1] >= a[0] > last
        n, last = n + a[-1] - a[0] + 1, a[-1]
    return n, last


c = raw[raw.cut].copy()
c[["listed", "last"]] = [listed(s) for s in c.LOCATION]
c["missing"] = c.NODES_USED - c.listed
assert (c.missing > 0).all()
hours = (raw.e - raw.a).clip(lower=0) / 3600
row = dict(jobs=len(raw), jobs_with_a_cut_list=len(c), share_of_their_nodes_missing=c.missing.sum() / c.NODES_USED.sum(), share_of_node_hours_of_these_jobs=(hours[c.index] * c.NODES_USED).sum() / (hours * raw.NODES_USED).sum(),
           share_of_node_hours_on_missing_nodes=(hours[c.index] * c.missing).sum() / (hours * raw.NODES_USED).sum())
a, e, last, miss, ix = c.a.values, c.e.values, c["last"].values, c.missing.values, c.index.values


def fill(t, unit, by):
    """index of the job for every pair of a time and a node, -1 without a candidate"""
    out, many = np.full(len(t), -1), 0
    for i, (x, u) in enumerate(zip(t, unit)):
        k = np.flatnonzero((a <= x) & (e >= x) & (last < u))
        if len(k):
            many += len(k) > 1
            out[i] = ix[k[np.argmax(miss[k])] if by == "missing" else k[np.argmin(e[k])]]
    return out, many


A = pd.read_parquet(T + "/theta_alerts.parquet")
none = A.job.values < 0
pairs = A.loc[none, ["t", "unit"]].drop_duplicates()
pairs["fill"], several = fill(pairs.t.values, pairs.unit.values, "missing")
new = A.loc[none, ["t", "unit"]].merge(pairs, on=["t", "unit"], how="left").fill.values.astype(int)
row.update(warnings=len(A), warnings_without_a_job=int(none.sum()), warnings_given_to_a_cut_list=int((new >= 0).sum()))
A.loc[none, "job"] = new
A.loc[none, "nodes"] = np.where(new >= 0, J.nodes.reindex(new).fillna(0).values, 0.0)
A.to_parquet(O + "/theta_alerts.parquet")

E, L = pd.read_parquet(T + "/theta_events.parquet"), pd.read_parquet(T + "/theta_losses.parquet")
f, several = fill(E.t.values, E.unit.values, "end")
hit = (~E.job.values.astype(bool)) & (f >= 0)
x = pd.DataFrame(dict(job=f[hit], S=E.t.values[hit], unit=E.unit.values[hit]))
x = x[~x.job.isin(L.job)].sort_values("S").drop_duplicates("job")
x["a"], x["E"], x["nodes"], x["units"] = (J[k].reindex(x.job).values for k in ("a", "e", "nodes", "units"))
print(x.assign(time=pd.to_datetime(x.S, unit="s"), hours_run=((x.S - x.a) / 3600).round(2), minutes_to_the_recorded_end=((x.E - x.S) / 60).round(2)).to_string(index=False))
E["job"] = E.job.values.astype(bool) | hit
E.to_parquet(O + "/theta_events.parquet")
lost = lambda d: float(((d.S - d.a).clip(lower=0) / 3600 * d.nodes).sum())
row.update(failures=len(E), failures_without_a_job=int((~E.job.values).sum() + hit.sum()), failures_given_to_a_cut_list=int(hit.sum()), of_these_ended_within_5_min=int(((x.E - x.S) <= 300).sum()),
           lost_jobs=len(L), lost_node_hours=lost(L), added_jobs=len(x), added_node_hours=lost(x))
cut = pd.read_json(T + "/theta_meta.json", typ="series")["cut"]
row.update(added_later=int((x.S >= cut).sum()), lost_node_hours_later=lost(L[L.S >= cut]), added_node_hours_later=lost(x[x.S >= cut]))
pd.concat([L, x.astype(L.dtypes.to_dict())[L.columns]]).sort_values("S").reset_index(drop=True).to_parquet(O + "/theta_losses.parquet")
for k in ("theta_jobs.parquet", "theta_meta.json"):
    shutil.copy(f"{T}/{k}", f"{O}/{k}")
pd.DataFrame([row]).to_csv(CSV, index=False)
print(pd.Series(row).to_string())
