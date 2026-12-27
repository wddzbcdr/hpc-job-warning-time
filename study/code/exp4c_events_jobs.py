"""Experiment 4c: for every node event of the replay, the job that ran on the node in the last scorable slot before the event, and how it ended relative to the onset."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
J = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
J["r"] = np.where(J.node < 1000, row[J.node.values], -1); J = J[J.r >= 0].drop_duplicates(["job", "a", "e", "node"]).sort_values(["r", "a"]); J["state"] = J.state.astype(str)
by = {r: (g.a.values, g.e.values, g.state.values, g.job.values, g.nn.values) for r, g in J.groupby("r")}
M = months(); M["r"] = row[M.node.values]
hwk = np.unique((M.r.values.astype("i8") * T + M.k.values)[M.hw.values]); drk = np.unique((M.r.values.astype("i8") * T + M.k.values)[M.dr.values])
rec = []
for r, k in zip(P.r.values, P.k.values):
    on = (k + t0) * 900  # start of the first anomalous slot
    w = [t for t in range(k - 1 - HI, k - LO) if t >= 0 and scor[r, t]]; t = w[-1]; c = (t + t0 + 1) * 900
    a, e, s, j, nn = by[r]; m = (a < c) & (e > c - 900)  # jobs on the node in that slot
    i = np.flatnonzero(m); i = i[np.argsort(-e[i])][0] if len(i) else -1  # the one that lasts longest
    n6 = r * np.int64(T) + k
    o = dict(r=r, k=k, shared=shared[k], hw=np.searchsorted(hwk, n6 + 24) > np.searchsorted(hwk, n6), dr=np.searchsorted(drk, n6 + 24) > np.searchsorted(drk, n6))
    # any NODE_FAIL job of the node that ends from 75 min before to 30 min after the onset
    z_ = (s == "NODE_FAIL") & (e > on - 4500) & (e <= on + 1800); o["nf_near"] = bool(z_.any()); o["nf_rel"] = float((e[z_].max() - on) / 60) if z_.any() else np.nan
    if i >= 0: o.update(state=s[i], rel=(e[i] - on) / 60, job=int(j[i]), nn=int(nn[i]), a=int(a[i]))
    rec.append(o)
E_ = pd.DataFrame(rec); E_.to_parquet(f"/tmp/work/ev_jobs_{WIN}.parquet")
def cls(x):
    if x.nf_near: return "1 NODE_FAIL around the onset"
    if not isinstance(x.state, str): return "6 no job found"
    if x.rel > 30: return "5 job runs on for >30 min after the onset"
    ab = x.state in ("FAILED", "CANCELLED", "OUT_OF_MEMORY", "PREEMPTED")
    if x.rel >= -30: return "2 job ends within 30 min of the onset, " + ("FAILED/CANCELLED etc." if ab else "COMPLETED/TIMEOUT")
    return "4 job had ended >30 min before the onset"
E_["cls"] = [cls(x) for x in E_.itertuples()]
E_["grp"] = np.where(E_.shared, "machine-wide", np.where(E_.hw, "isolated, hw alarm", "isolated, no alarm"))
t = pd.crosstab(E_.cls, E_.grp, margins=True); print(WIN); print(t.to_string())
print("NODE_FAIL end minus onset (min), isolated:", E_[(~E_.shared) & E_.nf_near].nf_rel.describe().round(1).to_dict())
print("jobs that run on: final state", E_[E_.cls.str.startswith("5")].state.value_counts().to_dict()); x = E_[E_.cls.str.startswith("5") & ~E_.shared]; print(" isolated: median further run (h)", round(x.rel.median() / 60, 2), "drain flag in 6 h", x.dr.mean().round(2))
A_ = ALERTS[(ALERTS.kind == "timely") & ALERTS.bud.isin([5, 50])].copy(); A_["k"] = A_.ev.astype(int)
z_ = A_.merge(E_, on=["r", "k"]); assert len(z_) == len(A_)
print(z_.groupby(["set", "bud", "cls"]).size().unstack(["set", "bud"]).fillna(0).astype(int).to_string())
