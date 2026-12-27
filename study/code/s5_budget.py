"""Priority 5, feasibility. Thresholds from the validation block at equal notification budgets, for the three released models; then what each evaluation standard would choose.
Alert: score above the threshold, one node silent for 60 minutes after an alert. Notification: alerts of the whole machine that fall within 60 minutes of the first one are one notification."""
import json, sys; sys.path.insert(0, "/tmp/work/code")
from common import *
from numba import njit
b = pd.read_parquet("/tmp/work/s3_base.parquet").set_index("i"); FN = pd.read_parquet("/tmp/work/s1_failing_nodes.parquet"); close = lambda t: (t + t0 + 1) * 900
JT = []                                                    # job targets: row, S, start, job, incident, for all periods with a label
for q in FN.itertuples():
    r = row[q.node] if q.node < 1000 else -1; j = b.loc[q.i]
    if r >= 0: JT.append((r, j.S if j.S == j.S else j.e, j.a, q.i, j.inc))
JT = np.array(JT)
def jobslots(x, H):
    d = {}
    for r, ref, a, u, c in JT:
        r = int(r); t = np.arange(int((ref - H * 60) // 900 - t0 - 1), int((ref - x * 60) // 900 - t0 + 1)); t = t[(t >= 0) & (t < T)]; m = (ref - close(t) >= x * 60) & (ref - close(t) <= H * 60) & (close(t) > a)
        for s in t[m]:
            if scor[r, s]: d.setdefault(r * T + int(s), []).append(int(u))
    return d
JS = {(x, H): jobslots(x, H) for x in (5, 30) for H in (90, 1440)}
@njit
def thin(n, t, S=4):
    k = np.zeros(len(n), np.bool_); ln, q = -1, -1
    for i in range(len(n)):
        if n[i] != ln: ln = n[i]; q = -1
        if t[i] >= q: k[i] = True; q = t[i] + S
    return k
@njit
def notif(ts, W=4):
    c = 0; q = -1
    for t in ts:
        if t >= q: c += 1; q = t + W
    return c
ev = [np.flatnonzero(EV[r]) for r in range(N)]
def load(s, q, part):
    k = np.cumsum(z[f"{part}_{s}_{q}_key"].astype("i8")); n = np.searchsorted(nodes, k // T); return n, k % T, z[f"{part}_{s}_{q}_score"]
def score(n, t):
    got = set(); 
    for a, x in zip(n, t):
        e = ev[a]; j = np.searchsorted(e, x + 1 + LO); 
        if j < len(e) and e[j] <= x + 1 + HI: got.add((a, e[j]))
    ids = n.astype("i8") * T + t; o = dict(node=len(got), slot=len({k for _, k in got}))
    for key, d in JS.items(): o[f"job{key[0]}_{key[1]}"] = len({u for i in ids for u in d.get(int(i), ())})
    return o
BUD = (0.1, 0.25, 0.5, 1, 2, 5); OUT = []
for q in FOLDS:
    vb, tb = np.flatnonzero(block == q - 1), np.flatnonzero(block == q); vd = scor[:, vb].any(0).sum() / 96; td = scor[:, tb].any(0).sum() / 96
    for s in "ABC":
        n, t, p = load(s, q, "val"); o = np.lexsort((t, n)); n, t, p = n[o], t[o], p[o]; r = np.sort(p)[::-1]; cand = np.unique(np.round(np.geomspace(1, len(r) - 1, 300)).astype(int)); C = []
        for c in cand:
            m = p > r[c]; a, x = n[m], t[m]; k = thin(a, x); C.append((r[c], notif(np.sort(x[k])) / vd, k.sum() / vd))
        C = np.array(C); tn, tt, tp = load(s, q, "test"); o = np.lexsort((tt, tn)); tn, tt, tp = tn[o], tt[o], tp[o]; floor = tp.min() if len(tp) else np.inf
        for B in BUD:
            ok = C[C[:, 1] <= B]; th = ok[:, 0].min() if len(ok) else np.inf; at_floor = bool(len(ok) == len(C)); m = p > th; a, x = n[m], t[m]; k = thin(a, x); v = score(a[k], x[k]); m = tp > th; a, x = tn[m], tt[m]; k2 = thin(a, x); w = score(a[k2], x[k2])
            OUT.append(dict(fold=q, set=s, budget=B, th=th, cover=bool(th >= floor * .999999 or not len(tp)), val_all=at_floor, val_rate=notif(np.sort(t[p > th][k])) / vd if k.any() else 0, val_node_alerts=k.sum() / vd, test_rate=notif(np.sort(x[k2])) / td if k2.any() else 0, test_node_alerts=k2.sum() / td, vdays=vd, tdays=td, **{"v_" + a_: b_ for a_, b_ in v.items()}, **{"t_" + a_: b_ for a_, b_ in w.items()}))
O = pd.DataFrame(OUT); O.to_parquet("/tmp/work/s5_budget.parquet"); pd.set_option("display.width", 250); print(O.drop(columns=["val_all"]).round(3).to_string())
