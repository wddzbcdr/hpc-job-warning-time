"""Experiment 10 (exploratory): an online rule that uses only the job stream, scored in jobs.
At time t a failed job on node n is 'suspicious' if the same user has at least 3 other jobs that started in the hour before the failed job began, or since, on other nodes, and under 20% of them have failed by t.
Alarm when a node collects k suspicious failures from at least u users within one hour; the node is then set aside for 24 h. Avoided = later suspicious failures on the node inside those 24 h."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
MAXN = 16; W = 3600; B = 10 ** 11; T0 = 1_500_000_000
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
D = D[(D.nn <= MAXN) & (D.node < 1000)].drop_duplicates(["job", "a", "e", "node"]); s = pd.Categorical(D.state.astype(str)); code = {c: i for i, c in enumerate(s.categories)}
D["bad"] = np.isin(s.codes, [code["FAILED"], code["NODE_FAIL"]]); D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup().astype("i4"); D["user"] = D.user.astype("i8")
J = D.drop_duplicates("j").sort_values("j")[["user", "a", "e", "bad"]].reset_index(drop=True)
def causal(bad, rows):  # for the rows: other jobs of the user started in [a-W, e], and failures of the user ended in [a-W, e], both without the node
    f = np.flatnonzero(bad); sj = np.sort(J.user.values * B + J.a.values - T0); fj = np.sort(J.user.values[f] * B + J.e.values[f] - T0)
    un = D.user.values * 1000 + D.node.values; _, c = np.unique(un, return_inverse=True); c = c.astype("i8"); sn = np.sort(c * B + D.a.values - T0); fb = bad[D.j.values]; fn = np.sort(c[fb] * B + D.e.values[fb] - T0)
    u, a, e, cn = D.user.values[rows], D.a.values[rows] - T0, D.e.values[rows] - T0, c[rows]; cnt = lambda arr, k: np.searchsorted(arr, k * B + e, "right") - np.searchsorted(arr, k * B + a - W, "left")
    return cnt(sj, u) - cnt(sn, cn), cnt(fj, u) - cnt(fn, cn)
def suspicious(bad):
    rows = np.flatnonzero(bad[D.j.values]); No, Fo = causal(bad, rows); m = (No >= 3) & ((Fo + .5) / (No + 1) < .2); q = D.iloc[rows[m]][["node", "a", "e", "user", "j"]].sort_values(["node", "e"]).reset_index(drop=True); return q
def run(q, k, u, hold=86400, w=3600):
    al = []; av = 0; tot = len(q); idle = 0
    for n, g in q.groupby("node", sort=False):
        e, a, us = g.e.values, g.a.values, g.user.values; until = -1; i0 = 0
        for i in range(len(e)):
            if a[i] < until: av += 1; continue         # would not have started on this node
            if e[i] <= until: continue
            while e[i] - e[i0] > w: i0 += 1
            sel = np.arange(i0, i + 1); sel = sel[e[sel] > until]
            if len(sel) >= k and len(set(us[sel])) >= u: al.append((n, e[i])); until = e[i] + hold
    return al, av, tot
bad = J.bad.values; q = suspicious(bad); print("suspicious failures", len(q), "nodes", q.node.nunique(), "days", (q.e // 86400).nunique(), "users", q.user.nunique()); q.to_parquet("/tmp/work/suspicious.parquet")
blk = J.user.values * B + J.a.values // 3600; srt = np.argsort(blk, kind="stable"); rng = np.random.default_rng(4); v = np.empty(len(J), bool); v[srt] = bad[np.lexsort((rng.random(len(J)), blk))]; qp = suspicious(v); print("placebo suspicious", len(qp))
days = (J.e.max() - J.a.min()) / 86400; out = {}
for k in (2, 3, 5, 10):
    for u in (1, 2):
        al, av, tot = run(q, k, u); ap, _, _ = run(qp, k, u); al = pd.DataFrame(al, columns=["node", "t"]); 
        # a useful alarm = at least one more suspicious failure on the node in the next 24 h
        z = {n: g.a.values for n, g in q.groupby("node")}; use = np.mean([((z[n] >= t) & (z[n] < t + 86400)).any() for n, t in al.values]) if len(al) else np.nan
        out[f"k{k}_u{u}"] = dict(alarms=len(al), nodes=int(al.node.nunique()), avoided=int(av), total=tot, share=av / tot, useful=float(use), placebo_alarms=len(ap)); print(k, u, out[f"k{k}_u{u}"], flush=True)
        if (k, u) == (3, 1): al.to_parquet("/tmp/work/online_alarms.parquet")
        if (k, u) == (2, 2): al.to_parquet("/tmp/work/online_alarms22.parquet")
json.dump(out, open("/tmp/work/exp10.json", "w"))
