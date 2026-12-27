"""Experiment 9c: node-attributable job failures with time-matched controls.
Control group of a job on node n = jobs of the same user that started within one hour of it and did not touch n (at least 3).
A node-day is flagged if failures exceed the controls' share (Poisson p < 1e-4, at least 3 failures) and at least two users show it.
Placebo: outcomes shuffled among the jobs of the same user that started in the same clock hour, so bursts of a user's own broken jobs stay in the null."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
from scipy.stats import poisson
MAXN = 16; W = 3600; B = 10 ** 11; T0 = 1_500_000_000
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
D = D[(D.nn <= MAXN) & (D.node < 1000)].drop_duplicates(["job", "a", "e", "node"]); s = pd.Categorical(D.state.astype(str)); keep = np.isin(s.codes, [i for i, c in enumerate(s.categories) if c in ("COMPLETED", "FAILED", "NODE_FAIL", "TIMEOUT")])
D["bad"] = np.isin(s.codes, [i for i, c in enumerate(s.categories) if c in ("FAILED", "NODE_FAIL")]); D = D[keep].copy(); D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup().astype("i4"); D["user"] = D.user.astype("i8")
J = D.drop_duplicates("j").sort_values("j")[["user", "a", "e", "bad", "nn"]].reset_index(drop=True); print("rows", len(D), "jobs", len(J), "failed share", round(J.bad.mean(), 3))
ku = J.user.values * B + J.a.values - T0; ou = np.argsort(ku, kind="stable"); kus = ku[ou]
un = (D.user.values * 1000 + D.node.values); _, unc = np.unique(un, return_inverse=True); kn = unc.astype("i8") * B + D.a.values - T0; on = np.argsort(kn, kind="stable"); kns = kn[on]
rj, rn = D.j.values, D.node.values; ju, jn_ = ku[rj], kn
lu, hu = np.searchsorted(kus, ju - W, "left"), np.searchsorted(kus, ju + W, "right"); ln, hn = np.searchsorted(kns, jn_ - W, "left"), np.searchsorted(kns, jn_ + W, "right"); day = (D.a.values // 86400).astype("i4"); usr = D.user.values.astype("i4")
def scan(bad):
    cu = np.r_[0, np.cumsum(bad[ou])]; cn = np.r_[0, np.cumsum(bad[rj][on])]; No = (hu - lu) - (hn - ln); Fo = (cu[hu] - cu[lu]) - (cn[hn] - cn[ln]); m = No >= 3; p = (Fo[m] + .5) / (No[m] + 1); f = bad[rj][m]
    d = pd.DataFrame(dict(node=rn[m], day=day[m], user=usr[m], f=f, E=p, x=(f > 0) & (p < .2))); g = d.groupby(["node", "day", "user"]).agg(n=("f", "size"), O=("f", "sum"), E=("E", "sum"), x=("x", "sum")).reset_index()
    h = g.assign(u=g.x > 0).groupby(["node", "day"]).agg(n=("n", "sum"), O=("O", "sum"), E=("E", "sum"), users=("u", "sum")).reset_index(); h["pv"] = poisson.sf(h.O - 1, h.E); return h
def show(h, nm):
    o = {}
    for u in (1, 2, 3): c = h[(h.pv < 1e-4) & (h.O >= 3) & (h.users >= u)]; o[u] = (len(c), c.node.nunique(), c.day.nunique(), int(c.O.sum()), round(float(c.E.sum())))
    print(nm, {f">={u} users (node-days, nodes, days, failed, expected)": v for u, v in o.items()}, flush=True); return o
bad = J.bad.values.astype("f8"); H = scan(bad); print("node-days with matched jobs", len(H)); real = show(H, "observed")
blk = J.user.values * B + J.a.values // 3600; srt = np.argsort(blk, kind="stable"); rng = np.random.default_rng(2); pl = []
for i in range(3): o = np.lexsort((rng.random(len(J)), blk)); v = np.empty(len(J)); v[srt] = bad[o]; pl.append(show(scan(v), f"placebo {i}"))
F = H[(H.pv < 1e-4) & (H.O >= 3) & (H.users >= 2)].copy(); F.to_parquet("/tmp/work/strict_node_days.parquet"); H.to_parquet("/tmp/work/strict_all.parquet"); json.dump(dict(real=real, placebo=pl), open("/tmp/work/exp9c.json", "w"), default=int)
