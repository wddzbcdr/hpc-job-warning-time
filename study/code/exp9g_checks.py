"""Experiment 9g: did any monitoring check see the flagged node faults, and how long until the operators drained the node? Raw Nagios record, 15-minute readings.
Span = from the start of the first failed job to the end of the last failed job of the flagged episode (consecutive days merged). Control = the same node seven days earlier (same clock span)."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
import numpy as np, pandas as pd
F = pd.read_parquet("/tmp/work/strict_node_days.parquet"); F["m"] = pd.to_datetime(F.day * 86400, unit="s").dt.strftime("%y-%m"); MS = [m for m in sorted(F.m.unique()) if glob.glob(f"/tmp/work/nag/bad_{m}.parquet")]; print("months", MS)
D = pd.concat([pd.read_parquet(f"/tmp/work/jobs_{m}.parquet", columns=["job", "node", "a", "e", "state", "nn", "user"]) for m in MS], ignore_index=True); D = D[D.node < 1000].drop_duplicates(["job", "a", "e", "node"]); D["bad"] = D.state.astype(str).isin(["FAILED", "NODE_FAIL"]); D["day"] = D.a // 86400
F = F[F.m.isin(MS)].sort_values(["node", "day"]); X = D[D.bad & (D.nn <= 16)].merge(F[["node", "day"]], on=["node", "day"]); g = X.groupby(["node", "day"]).agg(t0=("a", "min"), t1=("e", "max"), nf=("job", "size")).reset_index(); F = F.merge(g, on=["node", "day"])
B = pd.concat([pd.read_parquet(f"/tmp/work/nag/bad_{m}.parquet").assign(check=lambda d: d.check.astype(str)) for m in MS], ignore_index=True); B = B[B.node.isin(F.node.unique())]; K = pd.concat([pd.read_parquet(f"/tmp/work/nag/state_{m}.parquet") for m in MS], ignore_index=True); K = K[K.node.isin(F.node.unique())]
IGN = {"batchs::client::state"}; R = []
for r in F.itertuples():
    b = B[B.node == r.node]; k = K[(K.node == r.node)]; o = dict(node=r.node, day=r.day, date=pd.Timestamp(r.day * 86400, unit="s").strftime("%Y-%m-%d"), O=r.O, E=round(r.E, 1), users=r.users, span_h=round((r.t1 - r.t0) / 3600, 1))
    for nm, sh in (("", 0), ("c_", -7 * 86400)):
        a, z = r.t0 + sh, r.t1 + sh; w = b[(b.t >= a - 900) & (b.t <= z)]; q = k[(k.t >= a - 900) & (k.t <= z)]; o[nm + "n"] = len(q); o[nm + "state"] = bool((q.v > 0).any()); o[nm + "drain"] = bool(q.dr.any()); c = w[(w.v > 0) & ~w.check.isin(IGN)]; o[nm + "checks"] = ",".join(sorted(c.check.unique())) if len(c) else ""
        d = k[(k.t > a) & k.dr]; o[nm + "to_drain_h"] = round((d.t.min() - a) / 3600, 1) if len(d) else np.nan
    R.append(o)
R = pd.DataFrame(R); R.to_parquet("/tmp/work/exp9g.parquet"); n = len(R)
print(n, "node-days; read during the span:", (R.n > 0).sum()); ok = R.n > 0; okc = R.c_n > 0
print("scheduler label anomalous in the span %.3f (week before %.3f); drained in the span %.3f (%.3f); any other check firing %.3f (%.3f)" % (R[ok].state.mean(), R[okc].c_state.mean(), R[ok].drain.mean(), R[okc].c_drain.mean(), (R[ok].checks != "").mean(), (R[okc].c_checks != "").mean()))
print("checks:", R.checks[R.checks != ""].str.split(",").explode().value_counts().to_dict(), "| week before:", R.c_checks[R.c_checks != ""].str.split(",").explode().value_counts().to_dict())
for h in (24, 72, 168): print(f"drained within {h} h of the first failure: {(R.to_drain_h <= h).mean():.3f}, week before {(R.c_to_drain_h <= h).mean():.3f}")
print(R.sort_values("O", ascending=False).head(40)[["node", "date", "O", "E", "users", "span_h", "state", "drain", "checks", "to_drain_h"]].to_string())
