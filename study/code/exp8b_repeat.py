"""Experiment 8b: do nodes fail again soon? A node failure = a NODE_FAIL job outside machine-wide slots AND the node itself turns unavailable within an hour of the job's end
(in a multi-node job only the broken node does). Exposure = the node's own slots that are normal and busy, so the rates are per node-day in use."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
z_ = np.load("/tmp/work/jobs.npz"); jid, jn, ja, je, js, jnn = (z_[k] for k in ("job", "node", "a", "e", "s", "nn"))
nf = np.flatnonzero(js == 6); F = pd.DataFrame(dict(job=jid[nf], node=jn[nf], a=ja[nf], e=je[nf], nn=jnn[nf])); F["r"] = row[F.node.values]; F = F[F.r >= 0].copy(); F["k"] = F.e // 900 - t0; F = F[(F.k > 4) & (F.k < T - 10)]
F["mw"] = [shared[max(x - 1, 0):x + 5].any() for x in F.k]
F["own"] = [bool(anom[r, k - 1:k + 5].any() and not anom[r, k - 2]) for r, k in zip(F.r, F.k)]
print("rows", len(F), "| single-node jobs whose node turns unavailable", round(F[(F.nn == 1) & ~F.mw].own.mean(), 2), "| rows of multi-node jobs", round(F[(F.nn > 1) & ~F.mw].own.mean(), 3))
jobbed = np.zeros((N, T), bool)     # normal and with a recorded job; not limited to the weeks of the replay
order = np.flatnonzero(row[jn] >= 0)
r_, a_, e_ = row[jn[order]], np.clip(ja[order] // 900 - t0, 0, T - 1), np.clip(je[order] // 900 - t0, 0, T - 1)
d = np.zeros((N, T + 1), "i4"); np.add.at(d, (r_, a_), 1); np.add.at(d, (r_, e_ + 1), -1); jobbed = np.cumsum(d, 1)[:, :T] > 0
risk = jobbed & obs & ~anom; cum = np.concatenate([np.zeros((N, 1)), np.cumsum(risk, 1)], 1) / 96
E = F[F.own & ~F.mw].drop_duplicates(["r", "k"]).sort_values(["r", "k"]); base = len(E) / (risk.sum() / 96)
print("node failures", len(E), "nodes", E.r.nunique(), "days", len(set((E.k + t0) // 96)), "| per 1,000 node-days in use", round(base * 1000, 3)); out = dict(n=len(E), nodes=int(E.r.nunique()), base=base * 1000)
by = {r: g.k.values for r, g in E.groupby("r")}; rng = np.random.default_rng(5); D = 96
def rate(by, lo, hi):
    n = ex = 0.0
    for r, ks in by.items():
        for i, k in enumerate(ks):
            x0, x1 = min(k + 1 + lo * D, T), min(k + 1 + hi * D, T); nxt = ks[i + 1] if i + 1 < len(ks) else T
            if nxt < x0: continue
            x1 = min(x1, nxt + 1); n += (x0 <= nxt < x1); ex += cum[r, x1] - cum[r, x0]
    return n, ex
for lo, hi in ((0, 1), (1, 7), (7, 30), (30, 90)):
    n, ex = rate(by, lo, hi); b = []
    rs = list(by)
    for _ in range(400):  # resample nodes
        pick = rng.choice(rs, len(rs)); m = x = 0
        for r in pick: u = rate({r: by[r]}, lo, hi); m += u[0]; x += u[1]
        b.append(m / max(x, 1e-9) / base)
    out[f"{lo}-{hi}"] = dict(repeats=int(n), node_days=ex, ratio=n / max(ex, 1e-9) / base, ci=np.quantile(b, [.025, .975]).tolist()); print(f"{lo}-{hi} d after: repeats {int(n)} in {ex:.0f} node-days in use, ratio to mean {n / max(ex, 1e-9) / base:.1f} [{out[f'{lo}-{hi}']['ci'][0]:.1f}, {out[f'{lo}-{hi}']['ci'][1]:.1f}]")
json.dump(out, open("/tmp/work/exp8b.json", "w"))
