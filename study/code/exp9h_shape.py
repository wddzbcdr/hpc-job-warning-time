"""Experiment 9h: robustness of experiment 9c. Controls must also share the resource request (CPUs, GPUs, nodes, time limit, QOS, partition).
Placebo "shift": within user x request x day, outcomes are rotated along the submission order, so that blocks of consecutive bad submissions stay blocks but lose their tie to the node.
usage: exp9h_shape.py KEY(user|shape) PLACEBO(none|hour|shift) SEED"""
import sys, glob, json; import numpy as np, pandas as pd
from scipy.stats import poisson
KEY, PL, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]); W = 3600; B = 10 ** 11; T0 = 1_500_000_000; L = []
for f in sorted(glob.glob("/tmp/work/jobs_*.parquet")):
    d = pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user", "part"]); d["state"] = d.state.astype(str); d = d[(d.nn <= 16) & (d.node < 1000) & d.state.isin(["COMPLETED", "FAILED", "NODE_FAIL", "TIMEOUT"])]; d["bad"] = d.state.isin(["FAILED", "NODE_FAIL"]); x = pd.read_parquet(f.replace("/jobs_", "/raw/extra_")).drop_duplicates(["job", "a"]); d = d.merge(x, on=["job", "a"], how="left"); d["part"] = d.part.astype(str); L.append(d.drop(columns="state"))
D = pd.concat(L, ignore_index=True).drop_duplicates(["job", "a", "e", "node"]); del L; D["user"] = D.user.astype("i8")
D["g"] = D.groupby(["user"] if KEY == "user" else ["user", "cpus", "gres", "nnr", "limit", "qos", "part"], sort=False, dropna=False).ngroup().astype("i8"); D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup().astype("i4"); D = D[["j", "node", "a", "e", "user", "g", "sub", "bad"]].reset_index(drop=True)
J = D.drop_duplicates("j").sort_values("j").reset_index(drop=True); bad = J.bad.values.astype("f8"); rng = np.random.default_rng(SEED)
if PL == "hour": blk = J.g.values * B + J.a.values // 3600; s = np.argsort(blk, kind="stable"); v = np.empty(len(J)); v[s] = bad[np.lexsort((rng.random(len(J)), blk))]; bad = v
if PL == "shift":
    blk = J.g.values * 10 ** 6 + J.a.values // 86400; s = np.lexsort((J.a.values, J["sub"].values, blk)); bb = blk[s]; st = np.flatnonzero(np.r_[True, bb[1:] != bb[:-1]]); n = np.diff(np.r_[st, len(bb)]); off = (rng.random(len(n)) * n).astype(int); i = np.arange(len(bb)) - np.repeat(st, n); src = np.repeat(st, n) + (i + np.repeat(off, n)) % np.repeat(n, n); v = np.empty(len(J)); v[s] = bad[s][src]; bad = v
ku = J.g.values * B + J.a.values - T0; ou = np.argsort(ku, kind="stable"); kus = ku[ou]; _, unc = np.unique(D.g.values * 1000 + D.node.values, return_inverse=True); kn = unc.astype("i8") * B + D.a.values - T0; on = np.argsort(kn, kind="stable"); kns = kn[on]; rj = D.j.values; ju = ku[rj]
lu, hu = np.searchsorted(kus, ju - W, "left"), np.searchsorted(kus, ju + W, "right"); ln, hn = np.searchsorted(kns, kn - W, "left"), np.searchsorted(kns, kn + W, "right"); cu = np.r_[0, np.cumsum(bad[ou])]; cn = np.r_[0, np.cumsum(bad[rj][on])]; No = (hu - lu) - (hn - ln); Fo = (cu[hu] - cu[lu]) - (cn[hn] - cn[ln]); m = No >= 3
d = pd.DataFrame(dict(node=D.node.values[m], day=(D.a.values[m] // 86400).astype("i4"), user=D.user.values[m].astype("i4"), f=bad[rj][m], E=(Fo[m] + .5) / (No[m] + 1))); d["x"] = (d.f > 0) & (d.E < .2); g = d.groupby(["node", "day", "user"]).agg(n=("f", "size"), O=("f", "sum"), E=("E", "sum"), x=("x", "sum")).reset_index()
h = g.assign(u=g.x > 0).groupby(["node", "day"]).agg(n=("n", "sum"), O=("O", "sum"), E=("E", "sum"), users=("u", "sum")).reset_index(); h["pv"] = poisson.sf(h.O - 1, h.E); o = {}
for u in (1, 2, 3): c = h[(h.pv < 1e-4) & (h.O >= 3) & (h.users >= u)]; o[u] = (len(c), c.node.nunique(), c.day.nunique(), int(c.O.sum()), round(float(c.E.sum())))
print(KEY, PL, SEED, "matched rows", int(m.sum()), "node-days", len(h), {f">={u} users (node-days, nodes, days, failed, expected)": v for u, v in o.items()}, flush=True)
if PL == "none": h[(h.pv < 1e-4) & (h.O >= 3) & (h.users >= 2)].to_parquet(f"/tmp/work/nd_{KEY}.parquet")
