"""Experiment 9e: is there hardware evidence behind the flagged node-days? XID changes on the node inside the day, against the same nodes on other days and ordinary node-days."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
MS = [f[-13:-8] for f in sorted(glob.glob("/tmp/work/pages/xid_*.parquet"))]; print("months", MS)
C = pd.concat([pd.read_parquet(f"/tmp/work/pages/xid_{m}.parquet") for m in MS]); C["day"] = (C.t1 // 86400).astype(int); C = C[C.v > 0]
F = pd.read_parquet("/tmp/work/strict_node_days.parquet"); A = pd.read_parquet("/tmp/work/strict_all.parquet"); mo = lambda d: pd.to_datetime(d * 86400, unit="s").dt.strftime("%y-%m"); F = F[mo(F.day).isin(MS)].copy(); A = A[mo(A.day).isin(MS)].copy()
g = C.groupby(["node", "day"]).v.agg(lambda v: ",".join(str(x) for x in sorted(set(v)))).rename("xids"); F = F.join(g, on=["node", "day"]); A = A.join(g, on=["node", "day"]); has = lambda s, c: s.fillna("").str.split(",").apply(lambda l: any(str(x) in l for x in c))
fl = pd.MultiIndex.from_frame(F[["node", "day"]]); A["flag"] = pd.MultiIndex.from_frame(A[["node", "day"]]).isin(fl); O = A[~A.flag]; S = O[O.node.isin(F.node.unique())]
print("flagged node-days", len(F), "nodes", F.node.nunique())
for nm, c in (("any XID", list(range(1, 200))), ("13/31/43/45 (application)", (13, 31, 43, 45)), ("hardware 48/61-64/74/79/92/94/95/119", (48, 61, 62, 63, 64, 74, 79, 92, 94, 95, 119)), ("44", (44,)), ("31", (31,)), ("43", (43,))): print(f"{nm}: flagged {has(F.xids, c).mean():.3f} | same nodes, other days {has(S.xids, c).mean():.4f} | all other node-days {has(O.xids, c).mean():.4f}")
F["date"] = pd.to_datetime(F.day * 86400, unit="s").dt.strftime("%m-%d"); print(F.sort_values("O", ascending=False).head(30)[["node", "date", "O", "E", "users", "xids"]].round(1).to_string())
