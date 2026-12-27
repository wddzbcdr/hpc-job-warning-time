"""Experiment 8: a warning can also help jobs that have not started yet. Do nodes with an alert receive jobs that later end in NODE_FAIL more often than random node-times?
Second part: the simplest history rule, a node that had an isolated NODE_FAIL recently."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
z_ = np.load("/tmp/work/jobs.npz"); jid, jn, ja, je, js = (z_[k] for k in ("job", "node", "a", "e", "s"))
nf = np.flatnonzero(js == 6); F = pd.DataFrame(dict(job=jid[nf], node=jn[nf], a=ja[nf], e=je[nf])); F["r"] = row[F.node.values]; F = F[F.r >= 0]; k = F.e // 900 - t0
F["mw"] = [shared[max(x - 1, 0):x + 5].any() if 0 <= x < T else False for x in k]; F["g"] = F.groupby(["job", "a", "e"]).ngroup(); I = F[~F.mw]
print("NODE_FAIL node-rows", len(F), "outside machine-wide", len(I), "jobs", I.g.nunique())
rng = np.random.default_rng(3); H = 86400; pools = {}
for q in FOLDS:
    c_ = np.flatnonzero(block == q); r_, t_ = np.nonzero(scor[:, c_[0]:c_[-1] + 1]); pools[q] = (r_, t_ + c_[0])
S = I.sort_values(["r", "a"]); key = S.r.values.astype("i8") * 10 ** 10 + S.a.values; g = S.g.values
def fut(r, t, h):
    c = (np.asarray(t) + t0 + 1) * 900; b = np.asarray(r).astype("i8") * 10 ** 10; i = np.searchsorted(key, b + c, "right"); j = np.searchsorted(key, b + c + h, "right"); hit = j > i
    s = set()
    for x, y in zip(i[hit], j[hit]): s |= set(g[x:y])
    return int(hit.sum()), len(s)
out = {}
for h, nm in ((H, "24 h"), (7 * H, "7 d")):
    for B in (5, 50):
        for s in "ABC":
            d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == B)]; o = fut(d.r.values, d.t.values, h); R = []
            for _ in range(300):
                rr, tt = [], []
                for q, m in d.groupby("fold").size().items(): i = rng.integers(0, len(pools[q][0]), m); rr.append(pools[q][0][i]); tt.append(pools[q][1][i])
                R.append(fut(np.concatenate(rr), np.concatenate(tt), h))
            R = np.array(R); out[f"{s}_{B}_{nm}"] = dict(alerts=len(d), alerts_hit=o[0], jobs=o[1], rnd_alerts=float(R[:, 0].mean()), rnd_jobs=float(R[:, 1].mean()), p_jobs=float((R[:, 1] >= o[1]).mean()), p_alerts=float((R[:, 0] >= o[0]).mean()))
            print(nm, s, B, out[f"{s}_{B}_{nm}"])
# history rule: hazard after an isolated NODE_FAIL on the same node, against the mean hazard
busy = np.zeros(N); ok = scor.any(0); st = np.flatnonzero(ok); span = len(st) / 96
E = I.drop_duplicates(["r", "e"]).sort_values(["r", "e"]); base = len(E) / (N * span); print("isolated node failures", len(E), "nodes", E.r.nunique(), "per 1000 node-days", round(base * 1000, 3), "days with scorable slots", round(span))
gap = E.groupby("r").e.diff().dropna() / H
for d0, d1 in ((0, 1), (1, 7), (7, 30), (30, 90)):
    n = ((gap > d0) & (gap <= d1)).sum(); expo = 0.0
    for r, e in zip(E.r, E.e):
        x0, x1 = int((e + d0 * H) // 900 - t0), int((e + d1 * H) // 900 - t0); nx = E[(E.r == r) & (E.e > e)].e.min(); x2 = int(nx // 900 - t0) if nx == nx else T; expo += ok[max(x0, 0):min(x1, x2, T)].sum() / 96
    print(f"{d0}-{d1} d after a failure: repeats {n}, node-days {expo:.0f}, per 1000 {n / max(expo, 1e-9) * 1000:.2f}, ratio to mean {n / max(expo, 1e-9) / base:.1f}"); out[f"repeat_{d0}_{d1}"] = dict(n=int(n), node_days=expo, ratio=n / max(expo, 1e-9) / base)
json.dump(out, open("/tmp/work/exp8.json", "w"))
