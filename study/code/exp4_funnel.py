"""Experiment 4a: from NODE_FAIL jobs to the ones that an alert 30-90 min ahead could have protected."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
J = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
J = J.drop_duplicates(["job", "a", "e", "node"])
F = J[J.state == "NODE_FAIL"].copy()
F["r"] = np.where(F.node < 1000, row[F.node.values], -1)
F["jid"] = F.groupby(["job", "a", "e"]).ngroup()
kend = F.e.values // 900 - t0
F["k"] = kend
# reproduce nfjob: all nodes labelled around the end
S = shared
def around(r, k):  # labelled slots between k-1 and k+4
    if r < 0: return False, False
    w = slice(max(k - 1, 0), k + 5); return obs[r, w].sum() >= 3, anom[r, w].any()
x = [around(r, k) if 0 < k < T - 6 else (False, False) for r, k in zip(F.r.values, F.k.values)]
F["cov"] = [i[0] for i in x]; F["hit"] = [i[1] for i in x]
g = F.groupby("jid").agg(nn=("nn", "first"), rows=("node", "size"), cov=("cov", "sum"), hit=("hit", "sum"), k=("k", "first"), a=("a", "first"), e=("e", "first"), user=("user", "first"))
g["full"] = g["cov"] == g["rows"]
g["sh"] = [S[max(k - 1, 0):k + 5].any() if 0 <= k < T - 6 else False for k in g.k]
f = g[g.full]
print("NODE_FAIL jobs in the tables", len(g), "| with labels on all nodes", len(f), "| any node anomalous", (f.hit > 0).mean(), "| shared", f.sh.mean(), "| isolated", (~f.sh).sum(), "| isolated one-node", ((~f.sh) & (f.nn == 1)).sum())
# eligibility on each node of each job: a scorable slot t of the replay whose close lies 30-90 min before the job end while this job is running
WK = np.unique(week[test & scor.any(0)]); keep = test & np.isin(week, WK)
def leads(r, a, e, lo, hi):
    c = np.arange(max((e - hi * 60) // 900 - t0 - 1, 0), e // 900 - t0 + 1); close = (c + t0 + 1) * 900
    ok = (e - close >= lo * 60) & (e - close <= hi * 60) & (a <= close - 900 + 899) & (close > a); return c[ok]
rows = []
for r, a, e, j, nn, k in zip(F.r, F.a, F.e, F.jid, F.nn, F.k):
    o = dict(j=j, r=r, nn=nn, k=k, inweek=bool(0 <= k < T and keep[min(k, T - 1)]), run_min=(e - a) / 60)
    for nm, lo, hi in (("w30_90", 30, 90), ("w15_75", 15, 75), ("w60_120", 60, 120)):
        c = leads(r, a, e, lo, hi) if r >= 0 else np.array([], int)
        c = c[c < T]; o[nm] = bool(len(c) and (scor[r, c] & test[c]).any()); o[nm + "_running"] = len(c) > 0
    rows.append(o)
Q = pd.DataFrame(rows); q = Q.groupby("j").agg(nn=("nn", "first"), k=("k", "first"), inweek=("inweek", "first"), lab=("r", lambda v: (v >= 0).all()), run=("run_min", "first"), **{c: (c, "any") for c in Q if c.startswith("w")})
q["sh"] = g.sh.reindex(q.index)
q["day"] = pd.to_datetime((q.k + t0) * 900, unit="s").dt.strftime("%Y-%m-%d")
def line(nm, m): x = q[m]; print(f"{nm:58s} jobs {len(x):4d} one-node {(x.nn==1).sum():4d} multi {(x.nn>1).sum():4d} | outside shared {(~x.sh).sum():4d} | end slots {x.k.nunique():4d} days {x.day.nunique():3d}")
line("all NODE_FAIL jobs", q.k > -10**9); line("all nodes labelled", q.lab); m = q.lab & q.inweek
line("ends in one of the 56 test weeks", m); m2 = m & q.w30_90_running; line("  job already ran 30-90 min before its end", m2)
m3 = m2 & q.w30_90; line("  and a node could raise an alert then", m3)
line("  same, 15-75 min", m & q.w15_75); line("  same, 60-120 min", m & q.w60_120)
print("run time (min) quantiles of labelled jobs in test weeks", q[m].run.quantile([.1, .25, .5, .75, .9]).round(0).to_dict())
x = q[m3]; print("busiest end slots", x.groupby("k").size().sort_values(ascending=False).head(6).to_dict(), "top days", x.day.value_counts().head(6).to_dict())
x = q[m3 & (~q.sh)]; print("isolated eligible: days", x.day.nunique(), "jobs", len(x), x.day.value_counts().head(5).to_dict())
b = block[np.clip(q.k, 0, T - 1)]; print("eligible by test block", pd.Series(b[m3.values]).value_counts().sort_index().to_dict(), "| outside shared", pd.Series(b[(m3 & ~q.sh).values]).value_counts().sort_index().to_dict())
q.to_parquet("/tmp/work/nf_jobs.parquet"); F.to_parquet("/tmp/work/nf_rows.parquet")
# all blocks: how many NODE_FAIL jobs could train a model
print("NODE_FAIL jobs by block (all, outside shared):"); print(pd.DataFrame(dict(b=block[np.clip(q.k,0,T-1)], sh=q.sh, one=q.nn==1))[q.lab.values].groupby("b").agg(jobs=("sh","size"), isolated=("sh", lambda v:(~v.astype(bool)).sum()), one=("one","sum")).T.to_string())
