"""Experiment 10b (exploratory): streak rule. Matched job = the user has >= 3 other jobs elsewhere in the window and under 20% of them failed by then.
Alarm when the last k matched jobs that ended on the node within 2 h all failed and come from >= u users; the node is set aside for 24 h.
Target = failed jobs on the node-days flagged by experiment 9c. The alerts of the three models are scored on the same target with the same 24 h hold."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
MAXN = 16; W = 3600; B = 10 ** 11; T0 = 1_500_000_000
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
D = D[(D.nn <= MAXN) & (D.node < 1000)].drop_duplicates(["job", "a", "e", "node"]); s = pd.Categorical(D.state.astype(str)); code = {c: i for i, c in enumerate(s.categories)}; keep = np.isin(s.codes, [code[c] for c in ("COMPLETED", "FAILED", "NODE_FAIL", "TIMEOUT")])
D["bad"] = np.isin(s.codes, [code["FAILED"], code["NODE_FAIL"]]); D = D[keep]; D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup().astype("i4"); D["user"] = D.user.astype("i8"); D = D.reset_index(drop=True)
J = D.drop_duplicates("j").sort_values("j")[["user", "a", "e", "bad"]].reset_index(drop=True); un = D.user.values * 1000 + D.node.values; _, c = np.unique(un, return_inverse=True); c = c.astype("i8")
sj = np.sort(J.user.values * B + J.a.values - T0); sn = np.sort(c * B + D.a.values - T0); u_, a_, e_ = D.user.values, D.a.values - T0, D.e.values - T0; cnt = lambda arr, k: np.searchsorted(arr, k * B + e_, "right") - np.searchsorted(arr, k * B + a_ - W, "left"); No = cnt(sj, u_) - cnt(sn, c)
def matched(bad):
    f = np.flatnonzero(bad); fj = np.sort(J.user.values[f] * B + J.e.values[f] - T0); fb = bad[D.j.values]; fn = np.sort(c[fb] * B + D.e.values[fb] - T0); Fo = cnt(fj, u_) - cnt(fn, c); m = (No >= 3) & ((Fo + .5) / (No + 1) < .2)
    q = pd.DataFrame(dict(node=D.node.values[m], a=D.a.values[m], e=D.e.values[m], user=u_[m], f=fb[m])).sort_values(["node", "e", "a"], kind="stable"); return q
def alarms(q, k, u, w=7200, hold=86400):
    n, e, f, us, a = (q[x].values for x in ("node", "e", "f", "user", "a")); out = []
    st = np.where(f, 1, 0); reset = np.maximum.accumulate(np.where(~f | np.r_[True, n[1:] != n[:-1]], np.arange(len(n)), 0)); first = np.where(f & np.r_[True, n[1:] != n[:-1]], np.arange(len(n)), reset + (~f[reset]))
    i = np.flatnonzero(f & (np.arange(len(n)) - first + 1 >= k)); until = {}
    for x in i:
        if a[x] < until.get(n[x], -1): continue
        lo = x - k + 1
        if e[x] - e[lo] > w or a[lo] < until.get(n[x], -1): continue
        y = x
        while y > first[x] and e[x] - e[y - 1] <= w and a[y - 1] >= until.get(n[x], -1): y -= 1
        if len(set(us[y:x + 1])) >= u: out.append((n[x], e[x])); until[n[x]] = e[x] + hold
    return pd.DataFrame(out, columns=["node", "t"])
S = pd.read_parquet("/tmp/work/strict_node_days.parquet")[["node", "day", "O", "E", "users"]]; D["day"] = D.a // 86400; X = D[D.bad].merge(S, on=["node", "day"]); X = X.sort_values(["node", "a"]); print("target jobs", X.j.nunique(), "node-days", len(S))
def saved(al, X, hold=86400):
    h = set(); used = 0
    z = {n: (g.a.values, g.j.values) for n, g in X.groupby("node")}
    for n, t in al[["node", "t"]].values:
        if n in z: a, j = z[n]; i, k = np.searchsorted(a, [t, t + hold]); h |= set(j[i:k]); used += k > i
    return len(h), used
q = matched(J.bad.values); print("matched jobs", len(q), "failed", int(q.f.sum())); blk = J.user.values * B + J.a.values // 3600; srt = np.argsort(blk, kind="stable"); rng = np.random.default_rng(4); v = np.empty(len(J), bool); v[srt] = J.bad.values[np.lexsort((rng.random(len(J)), blk))]; qp = matched(v); out = {}
for k, u in ((3, 1), (5, 1), (10, 1), (3, 2), (5, 2), (5, 3)):
    al, ap = alarms(q, k, u), alarms(qp, k, u); n, us = saved(al, X); out[f"k{k}_u{u}"] = dict(alarms=len(al), placebo=len(ap), nodes=int(al.node.nunique()), saved=n, target=int(X.j.nunique()), useful=us); print(k, u, out[f"k{k}_u{u}"], flush=True); al.to_parquet(f"/tmp/work/streak_{k}_{u}.parquet")
# same target, test weeks and labelled nodes only: models against the rule
lab = set(nodes); tk = lambda t: np.clip(np.asarray(t) // 900 - t0, 0, T - 1).astype(int); Xt = X[X.node.isin(lab) & test[tk(X.a.values)]]; print("\nin the test blocks on labelled nodes: target jobs", Xt.j.nunique(), "node-days", Xt[["node", "day"]].drop_duplicates().shape[0])
for b in (5, 50):
    for s_ in "ABC":
        d = ALERTS[(ALERTS.set == s_) & (ALERTS.bud == b)]; al = pd.DataFrame(dict(node=d.node.values, t=(d.t.values + t0 + 1) * 900)); n, us = saved(al, Xt); hold = len(set(zip(al.node, al.t // 86400))); out[f"{s_}_{b}"] = dict(alerts=len(al), saved=n, useful=us, node_days=hold); print("model", s_, b, out[f"{s_}_{b}"])
for k, u in ((3, 2), (5, 2), (5, 1)):
    al = pd.read_parquet(f"/tmp/work/streak_{k}_{u}.parquet"); al = al[al.node.isin(lab) & test[tk(al.t.values)]]; n, us = saved(al, Xt); out[f"rule_{k}_{u}_test"] = dict(alarms=len(al), saved=n, useful=us, target=int(Xt.j.nunique())); print("rule", k, u, out[f"rule_{k}_{u}_test"])
json.dump(out, open("/tmp/work/exp10b.json", "w"), default=int)
