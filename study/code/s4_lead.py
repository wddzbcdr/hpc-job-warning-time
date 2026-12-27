"""Priority 4. The same released alerts scored against three clocks, with at least X minutes of warning (X = 5, 15, 30, 60) and at most H.
clock L: start of the node event in the label (snapshot time). clock E: recorded end of the NODE_FAIL job. clock S: last sign of life of its failing node (E where no heartbeat is available).
Unit for L: node events; for E and S: job runs; incidents are 30-minute chains of recorded ends, or onset slots for L. Chance: as many alerts at random scorable slots of the same test block, 1,000 draws. env WIN picks the alert table."""
import json, sys; sys.path.insert(0, "/tmp/work/code")
from common import *
b = pd.read_parquet("/tmp/work/s3_base.parquet"); FN = pd.read_parquet("/tmp/work/s1_failing_nodes.parquet"); b = b.set_index("i")
rng = np.random.default_rng(0); H = int(sys.argv[1]) if len(sys.argv) > 1 else 90; Xs = (5, 15, 30, 60); BUD = (5, 50)
close = lambda t: (t + t0 + 1) * 900
# targets: (row, reference time, start of the job or -inf, unit id, incident id)
ev = np.array([(r, (k + t0) * 900, -1, i, k) for i, (r, k) in enumerate(zip(P.r, P.k))]); J = []
for q in FN.itertuples():
    r = row[q.node] if q.node < 1000 else -1; j = b.loc[q.i]
    if r >= 0 and j.period == "test period": J.append((r, j.e, j.S if j.S == j.S else j.e, j.a, q.i, j.inc))
J = np.array(J); TG = {"L": ev, "E": J[:, [0, 1, 3, 4, 5]], "S": J[:, [0, 2, 3, 4, 5]]}
pools = {}
for f in FOLDS: r_, t_ = np.nonzero(scor & (block == f)[None]); pools[f] = r_.astype("i8") * T + t_
def slots(tg, x):
    """scorable slot id -> list of units it would catch"""
    key, un, ic = [], [], []
    for r, ref, a, u, c in tg:
        r = int(r); t = np.arange(int((ref - H * 60) // 900 - t0 - 1), int((ref - x * 60) // 900 - t0 + 1)); t = t[(t >= 0) & (t < T)]; m = (ref - close(t) >= x * 60) & (ref - close(t) <= H * 60) & (close(t) > a); t = t[m]; t = t[scor[r, t] & test[t]]; key += (r * T + t).tolist(); un += [int(u)] * len(t); ic += [int(c)] * len(t)
    o = np.argsort(key, kind="stable"); return np.array(key, "i8")[o], np.array(un)[o], np.array(ic)[o]
def hit(S, ids):
    k, u, c = S; lo, hi = np.searchsorted(k, ids, "left"), np.searchsorted(k, ids, "right"); m = hi > lo; ix = np.concatenate([np.arange(l, h) for l, h in zip(lo[m], hi[m])]) if m.any() else np.array([], int); return len(np.unique(u[ix])), len(np.unique(c[ix]))
R_ = []
for x in Xs:
    SL = {c: slots(TG[c], x) for c in TG}; n = {c: (len(np.unique(SL[c][1])), len(np.unique(SL[c][2]))) for c in SL}
    for s in "ABC":
        for B in BUD:
            d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == B)]; ids = d.r.values.astype("i8") * T + d.t.values; cnt = d.groupby("fold").size().to_dict()
            rd = {c: [] for c in SL}
            for _ in range(1000):
                g = np.concatenate([pools[f][rng.integers(0, len(pools[f]), m)] for f, m in cnt.items()])
                for c in SL: rd[c].append(hit(SL[c], g))
            for c in SL:
                h = hit(SL[c], ids); z_ = np.array(rd[c]); R_.append(dict(win=WIN, H=H, x=x, set=s, target=B, clock=c, n=n[c][0], n_inc=n[c][1], hits=h[0], inc=h[1], chance=z_[:, 0].mean(), lo=np.quantile(z_[:, 0], .025), hi=np.quantile(z_[:, 0], .975), chance_inc=z_[:, 1].mean(), hi_inc=np.quantile(z_[:, 1], .975)))
D_ = pd.DataFrame(R_); D_.to_parquet(f"/tmp/work/s4_{WIN}_{H}.parquet"); D_["cell"] = [f"{h}/{i} ({c:.1f}; {lo:.0f}-{hi:.0f})" for h, i, c, lo, hi in zip(D_.hits, D_.inc, D_.chance, D_.lo, D_.hi)]
print(WIN, "H", H, "| cell: units caught / incidents (chance mean; 95% range)"); print(D_.groupby(["clock", "x"]).agg(n=("n", "first"), n_inc=("n_inc", "first")).T.to_string()); print(D_.pivot_table(index=["target", "set", "clock"], columns="x", values="cell", aggfunc="first").to_string())
