"""Experiment 11b: excess job failures in the 24 hours after an alert, against the same users' same-request jobs elsewhere. No flagged node-days needed. Interval: resampling calendar weeks."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
B = 10 ** 11; T0 = 1_500_000_000; H = 86400; V = pd.read_parquet("/tmp/work/rows.parquet"); m = V.No >= 3; V = V[m]; key = V.node.values.astype("i8") * B + V.a.values - T0; assert (np.diff(key) >= 0).all(); cO = np.r_[0, np.cumsum(V.bad.values)]; cE = np.r_[0, np.cumsum((V.Fo.values + .5) / (V.No.values + 1))]; cS = np.r_[0, np.cumsum(V.Fo.values / V.No.values)]
def per(node, t):
    n, t = np.asarray(node).astype("i8"), np.asarray(t).astype("i8"); o = np.lexsort((t, n)); n, t = n[o], t[o]; z = t + H; z[:-1] = np.where(n[1:] == n[:-1], np.minimum(z[:-1], t[1:]), z[:-1]); i, j = np.searchsorted(key, n * B + t - T0), np.searchsorted(key, n * B + z - T0); return pd.DataFrame(dict(w=(t // 86400 + 3) // 7, jobs=j - i, O=cO[j] - cO[i], E=cE[j] - cE[i], S=cS[j] - cS[i]))
rng = np.random.default_rng(0); out = {}
def rep(nm, d):
    g = d.groupby("w")[["jobs", "O", "E", "S"]].sum(); i = rng.integers(0, len(g), (4000, len(g))); x = g.values[i].sum(1); r = x[:, 1] / x[:, 3]; dd = (x[:, 1] - x[:, 3]) / x[:, 0] * 100; out[nm] = dict(alerts=len(d), jobs=int(g.jobs.sum()), fail=float(g.O.sum()), exp=float(g.S.sum()), exp_smoothed=float(g.E.sum()), fail_pct=g.O.sum() / g.jobs.sum() * 100, exp_pct=g.S.sum() / g.jobs.sum() * 100, diff_pp=(g.O.sum() - g.S.sum()) / g.jobs.sum() * 100, lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)), ratio=g.O.sum() / g.S.sum(), rlo=float(np.percentile(r, 2.5)), rhi=float(np.percentile(r, 97.5))); print(nm, {k: round(float(v), 2) for k, v in out[nm].items()})
for b in (1, 5, 10, 50):
    for s in "ABC": d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == b)]; rep(f"{s}_{b}", per(d.node.values, (d.t.values + t0 + 1) * 900))
lab = np.zeros(1000, bool); lab[nodes] = True
for r in ("matched_u2", "matched_u1", "exit_rate_10", "exit_rate_5"): al = pd.read_parquet(f"/tmp/work/al_{r}.parquet"); w = lab[al.node.values] & test[np.clip(al.t.values // 900 - t0, 0, T - 1)]; rep(r, per(al.node.values[w], al.t.values[w]))
r_, t_ = np.nonzero(scor & test); i = rng.integers(0, len(r_), 13000); rep("random", per(nodes[r_[i]], (t_[i] + t0 + 1) * 900)); json.dump(out, open("/tmp/work/exp11b.json", "w"), default=float)
