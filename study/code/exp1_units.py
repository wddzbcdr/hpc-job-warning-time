"""Experiment 1: the same alerts scored in several units, each with two chance references.
Reference R: as many alerts per test block on random scorable slots (60 min silence). Reference S: actual alert times kept, nodes drawn at random among nodes free to alert."""
import sys, json, time; sys.path.insert(0, "/tmp/work/code")
from common import *
DR = 1000
rng = np.random.default_rng(20261226)
# ---- groupings of the 4,900 events
def chain(k, gap):
    u = np.unique(k); g = np.r_[0, np.cumsum(np.diff(u) > gap)]
    return g[np.searchsorted(u, k)]
def fac(*a): return pd.factorize(pd.MultiIndex.from_arrays(a))[0]
k = P.k.values; rk = P["rack"].values; sh = P.shared.values
G = {"node": np.arange(len(P)), "slot": fac(k, k * 0), "slot_rack": fac(k, rk), "chain60": chain(k, 4)}
cr = np.zeros(len(P), int)
for r in np.unique(rk): cr[rk == r] = chain(k[rk == r], 4)
G["rack_chain60"] = fac(rk, cr)
c = np.zeros(len(P), int); c[sh] = chain(k[sh], 4)
G["hybrid"] = fac(sh, np.where(sh, -1, rk), np.where(sh, c, cr))
G["day"] = pd.factorize(P.day)[0]
size = {g: np.bincount(v) for g, v in G.items()}
QUO = (0.1, 0.5)
def metrics(h):  # h: event indices caught in time
    o = {"node": len(h)}
    for g, v in G.items():
        if g == "node": continue
        n = size[g]; b = np.bincount(v[h], minlength=len(n)); f = b / n
        o[g + "_any"] = int((b > 0).sum()); o[g + "_mean"] = float(f.mean() * 100)
        for q in QUO: o[f"{g}_q{int(q*100)}"] = int((f >= q).sum())
    return o
ek = P.r.values * T + P.k.values; so = np.argsort(ek); eks = ek[so]
def hits_of(r, t):  # alerts (r,t) sorted by node, slot, silence applied; one event per alert, each event once
    a = r * T + t + 1; j = np.searchsorted(eks, a); ok = j < len(eks)
    L = np.full(len(a), 99); L[ok] = eks[j[ok]] - a[ok]
    m = (L >= LO) & (L <= HI) & (t + 1 + L < T)
    return np.unique(so[j[m]])
def silence(r, t):
    d = np.flatnonzero((np.diff(r) == 0) & (np.diff(t) < SIL))
    if not len(d): return r, t
    keep = np.ones(len(r), bool); keep[d + 1] = False
    return r[keep], t[keep]
pools = {}
for q in FOLDS:
    c_ = np.flatnonzero(block == q); r_, t_ = np.nonzero(scor[:, c_[0]:c_[-1] + 1]); 
    ok = block[c_[0] + t_] == q
    pools[q] = (r_[ok].astype("i4"), (t_[ok] + c_[0]).astype("i4"))
def draw_random(cnt):
    H = []
    for q, m in cnt.items():
        r, t = pools[q]; i = np.unique(rng.integers(0, len(r), m)); H.append(hits_of(*silence(r[i].astype(int), t[i].astype(int))))
    return np.concatenate(H)
def same_time(d):  # batches: alerts per slot, free nodes, unclaimed events ahead
    last = np.full(N, -99); cl = np.zeros(len(P), bool); B = []; b = -1
    idx = {}
    for i, (r, kk) in enumerate(zip(P.r.values, P.k.values)): idx.setdefault(kk, []).append((r, i))
    ev_of = {}
    for t, g in d.sort_values(["t", "r"]).groupby("t"):
        if block[t] != b: b = block[t]; last[:] = -99
        free = scor[:, t] & (t - last >= SIL)
        K = []
        seen = set()
        for x in range(t + 1 + LO, t + 2 + HI):
            for r, i in idx.get(x, ()):
                if free[r] and not cl[i] and r not in seen: K.append(i); seen.add(r)
        if K: B.append((len(g), int(free.sum()), np.array(K)))
        last[g.r.values] = t
        h = hits_of(g.r.values.astype(int), np.full(len(g), t)); cl[h] = True
    return B
def draw_same(B):
    H = []
    for m, f, K in B:
        h = rng.hypergeometric(len(K), f - len(K), m) if m < f else len(K)
        if h: H.append(rng.choice(K, h, replace=False))
    return np.unique(np.concatenate(H)) if H else np.array([], int)
def summ(X, obs):
    X = pd.DataFrame(X); o = {}
    for c in X:
        v = X[c].values; o[c] = dict(obs=obs[c], mean=float(v.mean()), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), p_ge=float((v >= obs[c] - 1e-12).mean()), p_le=float((v <= obs[c] + 1e-12).mean()))
    return o
if __name__ == "__main__":
    R_ = {"groups": {g: dict(n=len(s), largest=int(s.max()), singletons=int((s == 1).sum())) for g, s in size.items()}}
    HIT = {}
    for s, B in [x.split("_") for x in sys.argv[1].split(",")]:
        d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == int(B))]
        h = hits_of(*[d.sort_values(["r", "t"])[c].values.astype(int) for c in ("r", "t")])
        assert len(h) == (d.kind == "timely").sum()
        ob = metrics(h); cnt = d.groupby("fold").size().to_dict(); bt = same_time(d); t1 = time.time()
        R_[f"{s}_{B}"] = dict(alerts=len(d), random=summ([metrics(draw_random(cnt)) for _ in range(DR)], ob), same=summ([metrics(draw_same(bt)) for _ in range(DR)], ob))
        HIT[f"{s}_{B}"] = h.tolist()
        print(s, B, round(time.time() - t1, 1), flush=True)
    json.dump(dict(R=R_, H=HIT), open(f"/tmp/work/exp1_{WIN}_{sys.argv[1].split(',')[0]}.json", "w"))
