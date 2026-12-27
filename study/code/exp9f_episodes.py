"""Experiment 9f: merge flagged node-days into episodes, and look for simple explanations (partition, pinned users, first use after an outage)."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
F = pd.read_parquet("/tmp/work/strict_node_days.parquet"); print("columns", list(F.columns)); out = {}
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user", "part"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True); D = D[(D.node < 1000)].drop_duplicates(["job", "a", "e", "node"]); D["day"] = D.a // 86400; D["bad"] = D.state.astype(str).isin(["FAILED", "NODE_FAIL"])
for gap in (1, 3, 7):
    G = F.sort_values(["node", "day"]); new = (G.node != G.node.shift()) | (G.day - G.day.shift() > gap); G["ep"] = new.cumsum(); E = G.groupby("ep").agg(node=("node", "first"), d0=("day", "min"), d1=("day", "max"), n=("day", "size"), O=("O", "sum"), E=("E", "sum"), users=("users", "max")); ex = (E.O - E.E).sort_values(ascending=False)
    out[f"gap{gap}"] = dict(episodes=len(E), nodes=int(E.node.nunique()), one_day=int((E.n == 1).sum()), median_days=float((E.d1 - E.d0 + 1).median()), max_days=int((E.d1 - E.d0 + 1).max()), top10_share=float(ex.head(10).sum() / ex.sum()), top1_share=float(ex.iloc[0] / ex.sum())); print(gap, out[f"gap{gap}"])
    if gap == 1: E.to_parquet("/tmp/work/episodes.parquet"); E1 = E
X = D[(D.nn <= 16)].merge(F[["node", "day"]], on=["node", "day"]); base = D[D.nn <= 16]
print("\npartitions, share of small jobs on flagged node-days:"); print((X.part.astype(str).value_counts(normalize=True).head(8)).round(3).to_dict()); print("all:", (base.part.astype(str).value_counts(normalize=True).head(8)).round(3).to_dict())
print("failed jobs on flagged node-days by partition:", X[X.bad].part.astype(str).value_counts().head(8).to_dict())
# episodes by partition of the failing jobs
fp = X[X.bad].groupby(["node", "day"]).part.agg(lambda s: s.astype(str).value_counts().index[0]); print("main partition of failures per node-day:", fp.value_counts().head(8).to_dict())
# how concentrated in one user
fu = X[X.bad].groupby(["node", "day"]).user.agg(lambda s: s.value_counts(normalize=True).iloc[0]); print("share of failures from the largest user: median %.2f, under 0.9 in %d of %d" % (fu.median(), (fu < .9).sum(), len(fu)))
E1["x"] = E1.O - E1.E; E1["d"] = pd.to_datetime(E1.d0 * 86400, unit="s").dt.strftime("%Y-%m-%d"); print(E1.sort_values("x", ascending=False).head(15)[["node", "d", "n", "O", "E", "users"]].round(0).to_string()); json.dump(out, open("/tmp/work/exp9f.json", "w"), default=int)
