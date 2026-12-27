"""Row level table for experiments 11 and 12: every job row on a node (at most 16 nodes) with the failure share of its controls.
Controls: jobs of the same user with the same resource request that started within one hour and did not touch the node (at least 3)."""
import sys, glob; import numpy as np, pandas as pd
W = 3600; B = 10 ** 11; T0 = 1_500_000_000; L = []
for f in sorted(glob.glob("/tmp/work/jobs_*.parquet")):
    d = pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user", "part"]); d["state"] = d.state.astype(str); d = d[(d.nn <= 16) & (d.node < 1000) & d.state.isin(["COMPLETED", "FAILED", "NODE_FAIL", "TIMEOUT"])]; d["bad"] = d.state.isin(["FAILED", "NODE_FAIL"]); x = pd.read_parquet(f.replace("/jobs_", "/raw/extra_")).drop_duplicates(["job", "a"]); d = d.merge(x, on=["job", "a"], how="left"); d["part"] = d.part.astype(str); L.append(d.drop(columns="state"))
D = pd.concat(L, ignore_index=True).drop_duplicates(["job", "a", "e", "node"]); del L; D["user"] = D.user.astype("i8")
D["g"] = D.groupby(["user", "cpus", "gres", "nnr", "limit", "qos", "part"], sort=False, dropna=False).ngroup().astype("i8"); D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup().astype("i4"); D = D[["j", "node", "a", "e", "user", "g", "nn", "bad"]].reset_index(drop=True)
J = D.drop_duplicates("j").sort_values("j").reset_index(drop=True); bad = J.bad.values.astype("f8")
ku = J.g.values * B + J.a.values - T0; ou = np.argsort(ku, kind="stable"); kus = ku[ou]; _, unc = np.unique(D.g.values * 1000 + D.node.values, return_inverse=True); kn = unc.astype("i8") * B + D.a.values - T0; on = np.argsort(kn, kind="stable"); kns = kn[on]; rj = D.j.values; ju = ku[rj]
lu, hu = np.searchsorted(kus, ju - W, "left"), np.searchsorted(kus, ju + W, "right"); ln, hn = np.searchsorted(kns, kn - W, "left"), np.searchsorted(kns, kn + W, "right"); cu = np.r_[0, np.cumsum(bad[ou])]; cn = np.r_[0, np.cumsum(bad[rj][on])]
D["No"] = ((hu - lu) - (hn - ln)).astype("i4"); D["Fo"] = ((cu[hu] - cu[lu]) - (cn[hn] - cn[ln])).astype("i4"); D["user"] = D.user.astype("i4"); D["node"] = D.node.astype("i2"); D["nn"] = D.nn.astype("i2"); D.drop(columns="g").sort_values(["node", "a"]).to_parquet("/tmp/work/rows.parquet"); print(len(D), "matched", round((D.No >= 3).mean(), 3), "failed share", round(D.bad.mean(), 4))
