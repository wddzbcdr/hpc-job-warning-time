"""Experiment 4d: consistent eligibility counts, training size by block, event consequences by type, clusters."""
import sys, glob; sys.path.insert(0, "/tmp/work/code")
from common import *
from scipy.stats import beta
J = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
J = J.drop_duplicates(["job", "a", "e", "node"]); J["state"] = J.state.astype(str)
F = J[J.state == "NODE_FAIL"].copy(); F["jid"] = F.groupby(["job", "a", "e"]).ngroup(); F["r"] = np.where(F.node < 1000, row[F.node.values], -1)
ks = np.unique(week[test & scor.any(0)]); keep = test & np.isin(week, ks)
def el(r, a, e, lo, hi, mask):
    if r < 0: return False
    c = np.arange(max((e - hi * 60) // 900 - t0 - 1, 0), min(e // 900 - t0 + 1, T)); cl = (c + t0 + 1) * 900
    c = c[(e - cl >= lo * 60) & (e - cl <= hi * 60) & (cl > a)]; return bool(len(c) and (scor[r, c] & mask[c]).any())
allw = np.ones(T, bool)
for nm, lo, hi in (("30-90", 30, 90), ("15-75", 15, 75), ("60-120", 60, 120)):
    F["el"] = [el(r, a, e, lo, hi, test) for r, a, e in zip(F.r, F.a, F.e)]; F["el_all"] = [el(r, a, e, lo, hi, allw) for r, a, e in zip(F.r, F.a, F.e)]
    g = F.groupby("jid").agg(el=("el", "any"), el_all=("el_all", "any"), nn=("nn", "first"), e=("e", "first"), a=("a", "first"), lab=("r", lambda v: (v >= 0).all()), user=("user", "first"))
    g["k"] = g.e // 900 - t0; g["sh"] = [shared[max(k - 1, 0):k + 5].any() if 0 <= k < T else False for k in g.k]; g["day"] = g.e // 86400
    x = g[g.el]; n = len(x); s = x.k.nunique()
    print(f"{nm}: eligible {n} (all nodes labelled {x.lab.sum()}, one-node {(x.nn == 1).sum()}), outside machine-wide {(~x.sh).sum()}, end slots {s}, days {x.day.nunique()}, users {x.user.nunique()}; largest slot {x.k.value_counts().iloc[0]}; 0 hits -> 95% upper bound {1 - .05 ** (1 / n):.3f} (jobs), {1 - .05 ** (1 / s):.3f} (slots)")
    y = g[g.el_all]; b = block[np.clip(y.k, 0, T - 1)]; print("   eligible in any week with labels, by block (all / outside machine-wide):", {int(q): (int((b == q).sum()), int(((b == q) & ~y.sh.values).sum())) for q in np.unique(b)})
    if nm == "30-90": g.to_parquet("/tmp/work/nf_el.parquet")
# label lag: job end to first anomalous slot (start) on any of its nodes
lag = []
for j, q in F.groupby("jid"):
    e = q.e.iloc[0]; k = e // 900 - t0; v = []
    for r in q.r:
        if r < 0 or not (4 < k < T - 10): continue
        w = np.flatnonzero(anom[r, k - 1:k + 9]); 
        if len(w): v.append(((w[0] + k - 1 + t0) * 900 - e) / 60)
    if v: lag.append((j, min(v)))
lag = pd.DataFrame(lag, columns=["jid", "lag"]).set_index("jid").lag; sh = g.sh.reindex(lag.index)
for nm, v in (("all", lag), ("outside machine-wide", lag[~sh]), ("machine-wide", lag[sh])): print("label lag after the job end (min)", nm, len(v), v.quantile([.1, .25, .5, .75, .9]).round(1).to_dict(), "label after the job end", round((v > 0).mean(), 3), ">=15 min", round((v >= 15).mean(), 3))
