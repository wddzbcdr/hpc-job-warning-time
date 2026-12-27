"""Experiment 9d: what the scheduler label and NODE_FAIL say about the flagged node-days."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
F = pd.read_parquet("/tmp/work/strict_node_days.parquet"); A = pd.read_parquet("/tmp/work/strict_all.parquet"); F["fid"] = np.arange(len(F))
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True); D = D[D.node.isin(F.node.unique())].drop_duplicates(["job", "a", "e", "node"]); D["day"] = D.a // 86400; D["state"] = D.state.astype(str)
X = D[D.nn <= 16].merge(F[["node", "day", "fid", "users"]], on=["node", "day"]); X["bad"] = X.state.isin(["FAILED", "NODE_FAIL"]); X["dur"] = X.e - X.a; b = X[X.bad]
print("failed jobs on flagged node-days", len(b), "by state", b.state.value_counts().to_dict(), "median run s", b.dur.median(), "ran > 1 h", int((b.dur > 3600).sum())); print("users touched", b.user.nunique())
g = b.groupby("fid").agg(t1=("e", "min"), t2=("e", "max"), n=("e", "size"), nfail=("state", lambda v: (v == "NODE_FAIL").sum())); F = F.drop(columns="n").set_index("fid").join(g); F["r"] = row[F.node.values]; L = F[F.r >= 0].copy()
print("flagged node-days", len(F), "on labelled nodes", len(L), "| with any NODE_FAIL job", int((F.nfail > 0).sum()), "| span h median", round(((F.t2 - F.t1) / 3600).median(), 1))
k1, k2 = (L.t1 // 900 - t0).values, (L.t2 // 900 - t0).values; ok = (k1 > 8) & (k2 < T - 700); L, k1, k2 = L[ok], k1[ok], k2[ok]; r = L.r.values
seen = np.array([obs[x, a:c + 1].mean() for x, a, c in zip(r, k1, k2)]); during = np.array([anom[x, a:c + 1].any() for x, a, c in zip(r, k1, k2)]); before = np.array([anom[x, max(a - 4, 0):a].any() for x, a in zip(r, k1)])
def onset(x, a, h): return anom[x, a:a + int(h * 4)].any()
for h in (1, 6, 24, 72, 168): print(f"label anomalous at some point within {h} h after the first failure:", round(np.mean([onset(x, a, h) for x, a in zip(r, k1)]), 3), end="; ")
print("\nlabel observed share during the span", round(seen.mean(), 3), "| anomalous during the span", int(during.sum()), "of", len(L), round(during.mean(), 3), "| in the hour before", int(before.sum()))
rng = np.random.default_rng(0); C = A[(row[A.node.values] >= 0)].sample(20000, random_state=0); kc = (C.day.values * 96 + 48 - t0).astype(int); m = (kc > 8) & (kc < T - 700); rc = row[C.node.values][m]; kc = kc[m]
print("reference, ordinary node-days with jobs: anomalous within 24 h", round(np.mean([onset(x, a, 24) for x, a in zip(rc, kc)]), 3), "within 168 h", round(np.mean([onset(x, a, 168) for x, a in zip(rc, kc)]), 3))
z3 = L[L.users >= 3]; print("three users or more: n", len(z3), "anomalous during span", round(during[(L.users >= 3).values].mean(), 3)); L["during"] = during; L["w24"] = [onset(x, a, 24) for x, a in zip(r, k1)]; L.to_parquet("/tmp/work/strict_label.parquet")
big = L.sort_values("O", ascending=False).head(20); print("largest 20: failed", int(big.O.sum()), "anomalous during", int(big.during.sum())); print("excess failures on node-days without any anomalous slot during the span", int((L.O - L.E)[~L.during].sum()), "of", int((L.O - L.E).sum()))
nd = F.node.value_counts(); print("nodes with >=5 flagged days", int((nd >= 5).sum()), "their share of excess", round((F.O - F.E)[F.node.isin(nd[nd >= 5].index)].sum() / (F.O - F.E).sum(), 2)); print("excess by node, top 10 share", round((F.O - F.E).groupby(F.node).sum().sort_values(ascending=False).head(10).sum() / (F.O - F.E).sum(), 2))
