"""Experiment 6: the paper's retired-page rule, rebuilt from the raw counters of the months that are present, and what happened to the jobs on the node.
Part 1 repeats the published counts (rise = 15-min maximum above the last slot with a reading; 30-90 min; 60 min silence)."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
MS = [f[-9:-4] for f in sorted(glob.glob("/tmp/work/pages/*.npz"))]; print("months", MS)
rises = []
for run in ([["22-03", "22-04", "22-05", "22-06", "22-07", "22-08", "22-09"]] if len(MS) == 7 else [[m] for m in MS]):
    Z = [np.load(f"/tmp/work/pages/{m}.npz") for m in run]; A0 = min(int(z["A"]) for z in Z); A1 = max(int(z["A"]) + z["sbe0"].shape[1] for z in Z)
    for k in ("sbe", "dbe"):
        for g in range(4):
            a = np.full((1000, A1 - A0), -1, "i4")
            for z in Z:
                o = int(z["A"]) - A0; w = z[f"{k}{g}"]; a[:, o:o + w.shape[1]] = np.maximum(a[:, o:o + w.shape[1]], w)
            fin = a >= 0; last = np.maximum.accumulate(np.where(fin, np.arange(a.shape[1]), -1), 1); prev = np.concatenate([np.full((1000, 1), -1), last[:, :-1]], 1)
            old = np.take_along_axis(a, np.maximum(prev, 0), 1); up = fin & (prev >= 0) & (a > old)
            for n, s in zip(*np.nonzero(up)): rises.append((n, s + A0 - t0, k, g, int(old[n, s]), int(a[n, s]), int(s - prev[n, s])))
Rz = pd.DataFrame(rises, columns=["node", "t", "kind", "gpu", "old", "new", "gap"]); print("all rises", len(Rz), "nodes", Rz.node.nunique())
Rz["r"] = row[Rz.node.values]; Rz = Rz[(Rz.r >= 0) & (Rz.t >= 0) & (Rz.t < T)]
Rz["utc"] = pd.to_datetime((Rz.t + t0) * 900, unit="s", utc=True)
S = Rz.sort_values(["node", "t"]).groupby(["node", "t"]).agg(kind=("kind", lambda x: "+".join(x)), gpu=("gpu", lambda x: "+".join(map(str, x))), old=("old", "max"), new=("new", "max"), gap=("gap", "max")).reset_index(); S["r"] = row[S.node.values]
nxt = []
for r, t in zip(S.r, S.t):
    k = np.flatnonzero(EV[r, t + 1:]); nxt.append(int(k[0] + 1) * 15 if len(k) else -1)
S["to_event"] = nxt; S["event_shared"] = [bool(shared[t + d // 15]) if d > 0 else None for t, d in zip(S.t, S.to_event)]
S["scorable"] = [bool(scor[r, t]) for r, t in zip(S.r, S.t)]; S["utc"] = pd.to_datetime((S.t + t0) * 900, unit="s", utc=True)
S["month"] = S.utc.dt.strftime("%y-%m")
# replay: alert only in scorable slots, silence of 60 minutes
al = []; lastt = {}
for i, x in S[S.scorable].iterrows():
    if x.t - lastt.get(x.node, -99) > SIL: al.append(i); lastt[x.node] = x.t
S["alert"] = S.index.isin(al); S["timely"] = S.alert & S.to_event.between((LO + 1) * 15, (HI + 1) * 15)
S.to_parquet("/tmp/work/page_rises.parquet")
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(S.drop(columns=["r"]).to_string()); print(S.groupby("month")[["scorable", "alert", "timely"]].sum())
