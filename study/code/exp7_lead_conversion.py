"""Experiment 7: how much of a nominal lead (measured to the label) is left for the job, and how many jobs even a perfect predictor of the label could protect."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
from scipy.stats import binom
z_ = np.load("/tmp/work/jobs.npz"); jid, jn, ja, je, js = (z_[k] for k in ("job", "node", "a", "e", "s"))
nf = np.flatnonzero(js == 6); F = pd.DataFrame(dict(job=jid[nf], node=jn[nf], a=ja[nf], e=je[nf])); F["r"] = row[F.node.values]; F["g"] = F.groupby(["job", "a", "e"]).ngroup()
# lag of the label behind the recorded job end, per job (first node to turn anomalous within -15..+135 min)
rows = []
for g, q in F.groupby("g"):
    e, a = int(q.e.iloc[0]), int(q.a.iloc[0]); k = e // 900 - t0; v = []
    if not (4 < k < T - 10): continue
    for r in q.r:
        if anom[r, k - 2]: continue                     # already anomalous half an hour before: not a new event
        w = np.flatnonzero(anom[r, k - 1:k + 9])
        if len(w): v.append(((w[0] + k - 1 + t0) * 900 - e) / 60)
    rows.append((g, a, e, k, min(v) if v else np.nan, bool(shared[max(k - 1, 0):k + 5].any()), bool(test[k]), len(q)))
L = pd.DataFrame(rows, columns=["g", "a", "e", "k", "lag", "mw", "test", "n"]); L["run"] = (L.e - L.a) / 60
print("NODE_FAIL jobs with a labelled node", len(L), "with a new label onset near the end", L.lag.notna().sum()); V = L[L.lag.notna()]
out = {}
for nm, m in (("all", V.g >= 0), ("machine-wide", V.mw), ("outside machine-wide", ~V.mw), ("test weeks", V.test)):
    v = V[m]; c = {l: round(float((l - v.lag > 0).mean()), 3) for l in (15, 30, 45, 60, 75, 90)}; h = {l: round(float((l - v.lag >= 30).mean()), 3) for l in (15, 30, 45, 60, 75, 90)}
    print(nm, "jobs", len(v), "end slots", v.k.nunique(), "median lag", round(v.lag.median(), 1), "| job still running when the label is L min away", c, "| >=30 min left for the job", h); out[nm] = dict(n=len(v), slots=int(v.k.nunique()), lag_q=v.lag.quantile([.1, .25, .5, .75, .9]).tolist(), alive=c, left30=h)
# one value per end slot, so that one incident counts once
s = V.groupby("k").lag.median(); print("per end slot: n", len(s), "median lag", round(s.median(), 1), {l: round(float((l - s > 0).mean()), 3) for l in (15, 30, 45, 60, 75, 90)}); out["per_slot"] = dict(n=len(s), lag_q=s.quantile([.1, .25, .5, .75, .9]).tolist(), alive={l: float((l - s > 0).mean()) for l in (15, 30, 45, 60, 75, 90)})
# perfect predictor of the label: alert at the earliest allowed slot of the window before every event of the replay
nfj = {r: g[["a", "e", "g"]].values for r, g in F.groupby("r")}; per = {}
for lo in (30, 60):
    H = set(); ev = 0; es = set()
    for r, k in zip(P.r, P.k):
        t = [x for x in range(k - 1 - HI, k - LO) if x >= 0 and scor[r, x]][0]; c = (t + t0 + 1) * 900; on = (k + t0) * 900
        hit = [g for a, e, g in nfj.get(r, []) if a < c and lo * 60 <= e - c and e <= on + 1800]
        if hit: H |= set(hit); ev += 1; es.add(k)
    per[lo] = (ev, len(H), len(es)); print(f"perfect predictor of the label, first allowed slot: events with a NODE_FAIL job that has >= {lo} min left {ev} of {len(P)} = {ev / len(P):.3f}; jobs {len(H)}; onset slots {len(es)} of {P.k.nunique()}")
out["oracle"] = {str(k): v for k, v in per.items()}
# sample size: jobs before and inside the test blocks, over the whole raw record
w = L.copy(); w["block"] = block[w.k]; tb = np.flatnonzero(test); w["when"] = np.where(w.k < tb[0], "before", "from first test week"); w = w[w.run >= 30]
print("NODE_FAIL jobs that ran >=30 min:"); print(w.groupby(["when", "mw"]).agg(jobs=("g", "size"), slots=("k", "nunique"), days=("k", lambda x: len(set((x + t0) // 96)))).to_string()); print("in test blocks", int(w.test.sum()))
# power of a one-sided exact test against 2% chance coverage, clusters as units
for n in (54, 75, 92, 138):
    c = next(c for c in range(n) if binom.sf(c - 1, n, .02) <= .05); print("n", n, "needs", c, "hits; power at 5/10/15/20% coverage", [round(float(binom.sf(c - 1, n, p)), 2) for p in (.05, .1, .15, .2)])
json.dump(out, open("/tmp/work/exp7.json", "w"), default=float); V.to_parquet("/tmp/work/label_lag.parquet")
