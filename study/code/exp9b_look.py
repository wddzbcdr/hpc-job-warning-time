import sys, glob; sys.path.insert(0, "/tmp/work/code")
from common import *
H = pd.read_parquet("/tmp/work/matched_node_days.parquet"); x = H[(H.pv < 1e-4) & (H.users >= 2) & (H.O >= 3)].copy(); x["m"] = pd.to_datetime(x.day * 86400, unit="s").dt.strftime("%y-%m")
print("flagged node-days by month", x.m.value_counts().sort_index().to_dict()); print("labelled nodes", (row[x.node.values] >= 0).mean().round(3)); print("top nodes", x.node.value_counts().head(12).to_dict())
for n, d in ((643, 19223), (222, 19140), (893, 18732), (754, 18746)):
    m = pd.to_datetime(d * 86400, unit="s").strftime("%y-%m"); J = pd.read_parquet(f"/tmp/work/jobs_{m}.parquet").drop_duplicates(["job", "a", "e", "node"]); J["state"] = J.state.astype(str); J["dur"] = J.e - J.a
    q = J[(J.node == n) & (J.e // 86400 == d) & (J.nn <= 16)]; o = J[(J.node != n) & (J.e // 86400 == d) & (J.nn <= 16) & J.user.isin(q.user.unique())].drop_duplicates(["job", "a", "e"])
    print("\nnode", n, pd.to_datetime(d * 86400, unit="s").date(), "partitions", q.part.astype(str).value_counts().to_dict())
    A = q.groupby("user").agg(n=("job", "size"), fail=("state", lambda v: v.isin(["FAILED", "NODE_FAIL"]).sum()), dur=("dur", "median")); B = o.groupby("user").agg(n_else=("job", "size"), fail_else=("state", lambda v: v.isin(["FAILED", "NODE_FAIL"]).sum()), dur_else=("dur", "median")); print(A.join(B).to_string())
    r = row[n]; k0 = d * 96 - t0; 
    if r >= 0: print("label by hour (anomalous slots of 4, day before .. day after):", " ".join(str(int(anom[r, k:k + 4].sum())) if obs[r, k:k + 4].any() else "-" for k in range(k0 - 48, k0 + 144, 4)))
    f = q[q.state == "FAILED"]; print("failed jobs by hour", np.bincount(((f.e - d * 86400) // 3600).astype(int), minlength=24).tolist())
