"""Experiment 4b: the released alerts scored against running jobs. An alert protects a job if a job that runs on the node at the close of the alert slot ends in NODE_FAIL lo-hi minutes later.
4c: what happened to the job on the node at each of the node events."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
W = {"main": (30, 90), "short": (15, 75), "long": (60, 120)}[WIN]
J = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user", "limit"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
J["r"] = np.where(J.node < 1000, row[J.node.values], -1); J = J[J.r >= 0].drop_duplicates(["job", "a", "e", "node"])
ST = J.state.astype(str).values
NF = J[ST == "NODE_FAIL"].copy(); NF["jid"] = NF.groupby(["job", "a", "e"]).ngroup()
nf = {r: g[["a", "e", "jid"]].values for r, g in NF.groupby("r")}
Q = pd.read_parquet("/tmp/work/nf_jobs.parquet")
elig = {"main": "w30_90", "short": "w15_75", "long": "w60_120"}[WIN]
# eligible set recomputed on jid of this script
EL = {}
for r, A in nf.items():
    for a, e, j in A:
        c = np.arange(max((e - W[1] * 60) // 900 - t0 - 1, 0), min(e // 900 - t0 + 1, T)); close = (c + t0 + 1) * 900
        c = c[(e - close >= W[0] * 60) & (e - close <= W[1] * 60) & (close > a)]
        if len(c) and (scor[r, c] & test[c]).any(): EL.setdefault(j, []).append(r)
print(WIN, "eligible NODE_FAIL jobs", len(EL)); 
kk = NF.drop_duplicates("jid").set_index("jid"); shj = {j: shared[max(int(kk.e[j]) // 900 - t0 - 1, 0):int(kk.e[j]) // 900 - t0 + 5].any() for j in EL}
def jobhits(r, t):
    H = {}; late = set()
    for x, s in zip(r, t):
        A = nf.get(x)
        if A is None: continue
        c = (s + t0 + 1) * 900
        for a, e, j in A:
            if a < c < e:
                L = (e - c) / 60
                if W[0] <= L <= W[1]: H.setdefault(j, []).append((x, s, L))
                elif L < W[0]: late.add(j)
    return H, late
rng = np.random.default_rng(1)
pools = {}
for q in FOLDS:
    c_ = np.flatnonzero(block == q); r_, t_ = np.nonzero(scor[:, c_[0]:c_[-1] + 1]); pools[q] = (r_.astype("i4"), (t_ + c_[0]).astype("i4"))
# fast chance: slots that would hit a job, as a set per fold
hitslot = {}
for r, A in nf.items():
    for a, e, j in A:
        c = np.arange(max((e - W[1] * 60) // 900 - t0 - 1, 0), min(e // 900 - t0 + 1, T)); close = (c + t0 + 1) * 900
        c = c[(e - close >= W[0] * 60) & (e - close <= W[1] * 60) & (close > a)]
        for s in c:
            if scor[r, s] and test[s]: hitslot[r * T + s] = j
hs = np.array(sorted(hitslot)); hj = np.array([hitslot[x] for x in hs])
def rnd(cnt):
    G = []
    for q, m in cnt.items():
        r, t = pools[q]; i = rng.integers(0, len(r), m); x = r[i].astype("i8") * T + t[i]; j = np.searchsorted(hs, x); j = np.minimum(j, len(hs) - 1); G.append(hj[j[hs[j] == x]])
    u = np.unique(np.concatenate(G)); return len(u), sum(not shj[j] for j in u)
R_ = dict(eligible=len(EL), eligible_isolated=sum(not v for v in shj.values()))
for B in (1, 5, 10, 50):
    for s in "ABC":
        d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == B)]
        H, late = jobhits(d.r.values, d.t.values); c = np.array([rnd(d.groupby("fold").size().to_dict()) for _ in range(1000)])
        o = dict(jobs=len(H), isolated=sum(not shj.get(j, False) for j in H), end_slots=len({int(kk.e[j]) // 900 for j in H}), late_only=len(late - set(H)), chance=float(c[:, 0].mean()), hi=float(np.quantile(c[:, 0], .975)), chance_iso=float(c[:, 1].mean()), hi_iso=float(np.quantile(c[:, 1], .975)), node_timely=int((d.kind == "timely").sum()))
        R_[f"{s}_{B}"] = o; print(s, B, o)
json.dump(R_, open(f"/tmp/work/exp4b_{WIN}.json", "w"))
