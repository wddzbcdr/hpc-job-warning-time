"""How far before the loss do alerts come? Alerts of each model on the failing node of an interrupted job, from the job start to the loss, against chance that keeps the alert times and moves the alerts to random scorable nodes, and against random slots."""
import sys; sys.path.insert(0, "/tmp/work/code")
from common import *
b = pd.read_parquet("/tmp/work/s3_base.parquet").set_index("i"); FN = pd.read_parquet("/tmp/work/s1_failing_nodes.parquet"); close = lambda t: (t + t0 + 1) * 900; rng = np.random.default_rng(0); J = []
for q in FN.itertuples():
    r = row[q.node] if q.node < 1000 else -1; j = b.loc[q.i]
    if r >= 0 and j.period == "test period": J.append((r, j.S if j.S == j.S else j.e, j.a, q.i, j.inc))
J = np.array(J); print("job-nodes", len(J), "jobs", len(set(J[:, 3])), "incidents", len(set(J[:, 4])))
def got(r, t, H, x=30):
    d = {}; 
    for a, s in zip(r, t): d.setdefault(a, []).append(s)
    U, I = set(), set()
    for rr, ref, a, u, c in J:
        for s in d.get(int(rr), ()):
            if a < close(s) and x * 60 <= ref - close(s) <= H * 60: U.add(u); I.add(c); break
    return len(U), len(I), U, I
sc_by_t = {}
for B in (5, 50):
    for s in "ABC":
        d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == B)]; r, t = d.r.values, d.t.values
        for H in (90, 360, 1440):
            g = got(r, t, H); c = []
            for _ in range(200):
                rr = np.empty(len(t), int); o = np.argsort(t); ut, st = np.unique(t[o], return_index=True); st = np.r_[st, len(t)]
                for u, a, z_ in zip(ut, st[:-1], st[1:]):
                    if u not in sc_by_t: sc_by_t[u] = np.flatnonzero(scor[:, u])
                    p = sc_by_t[u]; rr[o[a:z_]] = rng.choice(p, z_ - a, replace=False) if len(p) >= z_ - a else rng.choice(p, z_ - a)
                c.append(got(rr, t, H)[:2])
            c = np.array(c); print(f"target {B:2d} {s} H {H:4d}: jobs {g[0]:3d} incidents {g[1]:2d} | same times, random nodes: jobs {c[:,0].mean():.1f} [{np.quantile(c[:,0],.025):.0f}, {np.quantile(c[:,0],.975):.0f}] incidents {c[:,1].mean():.1f} [{np.quantile(c[:,1],.025):.0f}, {np.quantile(c[:,1],.975):.0f}]", "by incident", pd.Series([b.loc[int(u)].inc for u in g[2]]).value_counts().head(3).to_dict())
