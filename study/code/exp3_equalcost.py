"""Experiment 3: thresholds re-tuned on the validation block for a budget counted in fleet notifications (60 min merging) instead of node alerts.
Uses cached scores only. A threshold below the cached range of the test block cannot be replayed and is reported as such."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from exp1_units import *
from exp2_notify import DAYS
from numba import njit
EVI = EV.astype(np.uint8); OBS = obs.astype(np.uint8)
@njit(cache=False)
def rep(r, t, EVI, OBS, lo, hi, T):
    n = len(r); kd = np.full(n, -1, np.int8); quiet = -1; last = -1
    for i in range(n):
        if r[i] != last: last = r[i]; quiet = -1
        if t[i] < quiet: continue
        quiet = t[i] + 4; kd[i] = 0
        for L in range(hi + 1):
            k = t[i] + 1 + L
            if k >= T: kd[i] = 4; break
            if EVI[r[i], k]: kd[i] = 2 if L < lo else 1; break
            if not OBS[r[i], k]: kd[i] = 4
    return kd
def fleet(t, kd):  # false, total and true fleet notifications
    o = np.argsort(t, kind="stable"); t, kd = t[o], kd[o]
    return _fleet(t, kd)
@njit(cache=False)
def _fleet(t, kd):
    op = -99; f = 0; n = 0; tr = 0; hit = False; bad = False
    for i in range(len(t)):
        if t[i] - op >= 4:
            if op >= 0: n += 1; tr += hit; f += (not hit) and bad
            op = t[i]; hit = False; bad = False
        if kd[i] == 1: hit = True
        elif kd[i] in (0, 2): bad = True
    if op >= 0: n += 1; tr += hit; f += (not hit) and bad
    return f, n, tr
def slots(name):
    key = np.cumsum(z[name + "_key"].astype(np.int64)); return row[key // T], key % T, z[name + "_score"]
s = sys.argv[1]; out = {}
for x in (0.1, 0.25, 0.5, 1.0, 2.0):
    H = []; f = n = tr = fa = al = 0; trunc = []
    for q in FOLDS:
        r, t, p = slots(f"val_{s}_{q}"); vd = len(np.unique((np.flatnonzero((block == q - 1) & scor.any(0)) + t0) // 96))
        rk_ = np.sort(p)[::-1]; best = rk_[0]; ok = False
        for c in np.unique(np.round(np.geomspace(1, len(p) - 1, 160)).astype(int)):
            m = p > rk_[c]; kd = rep(r[m], t[m], EVI, OBS, LO, HI, T); g = kd >= 0
            if fleet(t[m][g], kd[g])[0] <= x * vd: best = rk_[c]; deep = c == len(p) - 1
        r, t, p = slots(f"test_{s}_{q}"); lim = p.min() if len(p) else np.inf
        if best < lim - 1e-9: trunc.append(int(q))
        m = p > best; kd = rep(r[m], t[m], EVI, OBS, LO, HI, T); g = kd >= 0
        a = fleet(t[m][g], kd[g]); f += a[0]; n += a[1]; tr += a[2]; al += int(g.sum()); fa += int(np.isin(kd, (0, 2)).sum())
        H.append(hits_of(r[m][g], t[m][g]))
    h = np.concatenate(H); mt = metrics(h)
    out[x] = dict(target_per_day=x, false_fleet_per_day=f / DAYS, fleet_notifications=n, true_fleet=tr, node_alerts=al, node_false_per_1000=fa / NODE_DAYS * 1000, node=mt["node"], slot=mt["slot_any"], chain60=mt["chain60_any"], hybrid=mt["hybrid_any"], blocks_below_cache=trunc)
    print(s, out[x], flush=True)
json.dump(out, open(f"/tmp/work/exp3_{s}.json", "w"))
