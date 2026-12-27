"""Experiment 11: how many node-attributable job failures come after an alert, if every alert sets the node aside for 24 hours?
Sources: released alerts of the three models, random alerts, an LSF-style exit-rate threshold, and an online matched-control test (uses only jobs that have ended).
Target: failed small jobs on node-days flagged with same-user same-request controls (nd_shape). usage: exp11_score.py real|placebo SEED"""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
from numba import njit
from scipy.stats import poisson
MODE, SEED = sys.argv[1], int(sys.argv[2]); W = 3600; B = 10 ** 11; T0 = 1_500_000_000; H = 86400; rng = np.random.default_rng(SEED)
D = pd.read_parquet("/tmp/work/rows.parquet"); X = pd.concat([pd.read_parquet(f, columns=["job", "a", "sub"]) for f in sorted(glob.glob("/tmp/work/raw/extra_*.parquet"))]) if MODE == "placebo" else None
F = pd.read_parquet("/tmp/work/nd_shape.parquet")[["node", "day"]]; D["day"] = D.a // 86400; k = pd.MultiIndex.from_frame(F); D["tgt"] = D.bad & np.isin(D.node.values.astype("i8") * 100000 + D.day.values, F.node.values.astype("i8") * 100000 + F.day.values)
if MODE == "placebo":   # rotate (outcome, run time) along the start order within user and day; blocks stay blocks, the tie to the node is lost
    J = D.drop_duplicates("j")[["j", "a", "e", "user", "bad"]]; blk = J.user.values.astype("i8") * 10 ** 6 + J.a.values // 86400; s = np.lexsort((J.j.values, J.a.values, blk)); bb = blk[s]; st = np.flatnonzero(np.r_[True, bb[1:] != bb[:-1]]); n = np.diff(np.r_[st, len(bb)]); off = (rng.random(len(n)) * n).astype(int); i = np.arange(len(bb)) - np.repeat(st, n); src = np.repeat(st, n) + (i + np.repeat(off, n)) % np.repeat(n, n)
    b2 = np.empty(len(J), bool); d2 = np.empty(len(J), "i8"); b2[s] = J.bad.values[s][src]; d2[s] = (J.e - J.a).values[s][src]; o = np.argsort(J.j.values); jj = J.j.values[o]; pos = o[np.searchsorted(jj, D.j.values)]; D["bad"] = b2[pos]; D["e"] = D.a.values + d2[pos]
# online controls: same user, started from one hour before this job until its end, on other nodes; failures count once they have ended
J = D.drop_duplicates("j")[["user", "a", "e", "bad"]]; u = D.user.values.astype("i8"); c = np.unique(u * 1000 + D.node.values, return_inverse=True)[1].astype("i8"); a_, e_ = D.a.values - T0, D.e.values - T0; ju = J.user.values.astype("i8"); q = lambda arr, kk: np.searchsorted(arr, kk * B + e_, "right") - np.searchsorted(arr, kk * B + a_ - W, "left"); fb = D.bad.values
No = q(np.sort(ju * B + J.a.values - T0), u) - q(np.sort(c * B + a_), c); f = J.bad.values; Fo = q(np.sort(ju[f] * B + J.e.values[f] - T0), u) - q(np.sort(c[fb] * B + e_[fb]), c); D["on"] = No >= 3; D["p"] = (np.maximum(Fo, 0) + .5) / (No + 1)
S = D.sort_values(["node", "e"], kind="stable"); M = S[S.on]
crit = np.array([next(o for o in range(3, 4000) if poisson.sf(o - 1, x) < 1e-4) for x in np.arange(0, 60, .02) + .01])
@njit
def online(node, a, e, bad, p, user, crit, w, hold, minu):
    out = []; lo = 0; until = -1; O = 0.; E = 0.
    for i in range(len(node)):
        if i and node[i] != node[i - 1]: lo = i; O = 0.; E = 0.; until = -1
        if a[i] < until: continue_ = True
        else: continue_ = False
        O += 0 if continue_ else bad[i]; E += 0 if continue_ else p[i]
        while e[i] - e[lo] > w or a[lo] < until and lo < i:
            if not (a[lo] < until): O -= bad[lo]; E -= p[lo]
            lo += 1
        if continue_ or not bad[i] or O < 3: continue
        if E < 59.9 and O >= crit[int(max(E, 0) / .02)]:
            us = [-1]
            for x in range(lo, i + 1):
                if bad[x] and p[x] < .2 and a[x] >= until and user[x] not in us: us.append(user[x])
            if len(us) - 1 >= minu: out.append((node[i], e[i])); until = e[i] + hold; O = 0.; E = 0.; lo = i
    return out
@njit
def rate(node, a, e, bad, r, w, hold):
    out = []; lo = 0; until = -1; b = np.flatnonzero(bad)
    for x in range(len(b)):
        i = b[x]
        if x and node[i] != node[b[x - 1]]: lo = x; until = -1
        while e[i] - e[b[lo]] > w: lo += 1
        if a[i] >= until and x - lo + 1 >= r: out.append((node[i], e[i])); until = e[i] + hold
    return out
V = D.sort_values(["node", "a"], kind="stable"); key = V.node.values.astype("i8") * B + V.a.values - T0; cs = {n: np.r_[0, np.cumsum(v)] for n, v in (("jobs", np.ones(len(V))), ("tgt", V.tgt.values), ("ok", ~V.bad.values), ("fail", V.bad.values), ("m", V.No.values >= 3), ("mf", (V.No.values >= 3) & V.bad.values), ("mE", np.where(V.No.values >= 3, (V.Fo.values + .5) / (V.No.values + 1), 0)))}
def score(node, t, hold=H):
    n, t = np.asarray(node).astype("i8"), np.asarray(t).astype("i8"); o = np.lexsort((t, n)); n, t = n[o], t[o]; z = t + hold; z[:-1] = np.where(n[1:] == n[:-1], np.minimum(z[:-1], t[1:]), z[:-1]); i, j = np.searchsorted(key, n * B + t - T0), np.searchsorted(key, n * B + z - T0); r = {x: float((c[j] - c[i]).sum()) for x, c in cs.items()}; r["hours"] = float((z - t).sum() / 3600); r["useful"] = int((cs["tgt"][j] > cs["tgt"][i]).sum()); r["alerts"] = len(n); return r
lab = np.zeros(1000, bool); lab[nodes] = True; tk = lambda t: np.clip(np.asarray(t) // 900 - t0, 0, T - 1).astype(int); intest = lab[V.node.values] & test[tk(V.a.values)]; out = {"target_all": int(V.tgt.sum()), "target_test": int(V.tgt.values[intest].sum()), "node_days_test": int(V[intest & V.tgt.values][["node", "day"]].drop_duplicates().shape[0])}; print(MODE, out)
args = [M[x].values for x in ("node", "a", "e")] + [M.bad.values.astype("f8"), M.p.values, M.user.values, crit]; rules = {f"matched_u{m}": online(*args, 7200, H, m) for m in (1, 2)}; A3 = [S[x].values for x in ("node", "a", "e", "bad")]
for r in (3, 5, 10, 20): rules[f"exit_rate_{r}"] = rate(*A3, r, 300, H)
for nm, al in rules.items():
    al = np.array(al); a = score(al[:, 0], al[:, 1]); w = lab[al[:, 0]] & test[tk(al[:, 1])]; b = score(al[w, 0], al[w, 1]) if w.any() else {}; out[nm] = dict(all=a, test=b); print(nm, "all", {k: round(v) for k, v in a.items()}, "| test", {k: round(v) for k, v in b.items()}, flush=True)
    if MODE == "real": pd.DataFrame(al, columns=["node", "t"]).to_parquet(f"/tmp/work/al_{nm}.parquet")
if MODE == "real":
    pools = {}
    for q_ in FOLDS: c_ = np.flatnonzero(block == q_); r_, t_ = np.nonzero(scor[:, c_[0]:c_[-1] + 1]); pools[q_] = (r_, t_ + c_[0])
    for b in (5, 50):
        for s in "ABC":
            d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == b)]; a = score(d.node.values, (d.t.values + t0 + 1) * 900); R_ = []
            for _ in range(200):
                rr, tt = [], []
                for q_, m in d.groupby("fold").size().items(): i = rng.integers(0, len(pools[q_][0]), m); rr.append(pools[q_][0][i]); tt.append(pools[q_][1][i])
                x = score(nodes[np.concatenate(rr)], (np.concatenate(tt) + t0 + 1) * 900); R_.append((x["tgt"], x["useful"]))
            R_ = np.array(R_); a["rnd_tgt"], a["rnd_lo"], a["rnd_hi"] = R_[:, 0].mean(), *np.percentile(R_[:, 0], [2.5, 97.5]); a["rnd_useful"] = R_[:, 1].mean(); out[f"{s}_{b}"] = a; print("model", s, b, {k: round(v, 1) for k, v in a.items()}, flush=True)
json.dump(out, open(f"/tmp/work/exp11_{MODE}{SEED}.json", "w"), default=float)
