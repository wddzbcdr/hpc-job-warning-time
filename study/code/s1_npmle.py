"""Priority 1c. How long after the recorded job end does the scheduler check turn bad? Interval-censored (Turnbull) estimate.
Each job gives (lo, hi]: last ok snapshot and first bad snapshot relative to the recorded end. One value per incident: the median job."""
import json, numpy as np, pandas as pd
L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); q = L[(L.nraw > 0) & L.hi.notna()].copy()
near = q[(q.hi > -15) & (q.hi <= 45)]; print("jobs with an onset between -15 and +45 min", len(near), "of", len(L), "| incidents", near.inc.nunique())
def turnbull(lo, hi, w=None, it=3000):
    p = np.unique(np.r_[lo, hi]); mid = np.arange(-30, 45.01, .5); A = (mid[None] > lo[:, None]) & (mid[None] <= hi[:, None]); s = np.full(len(mid), 1 / len(mid)); w = np.ones(len(lo)) if w is None else w
    for _ in range(it): d = A @ s; s = s * ((w / d) @ A) / w.sum()
    return mid, s
def q_(mid, s, p): return float(mid[np.searchsorted(np.cumsum(s), p)])
one = near.sort_values("hi").groupby("inc").agg(lo=("lo", "median"), hi=("hi", "median"), n=("i", "size")).reset_index(); one["lo"] = np.maximum(one.lo, one.hi - 15.01)
for nm, x in (("jobs", near), ("incidents", one)):
    lo, hi = np.maximum(x.lo.values, x.hi.values - 15.01), x.hi.values; mid, s = turnbull(lo, hi); print(nm, len(x), "observed first bad snapshot: median", round(float(np.median(hi)), 1), "q10/25/75/90", np.quantile(hi, [.1, .25, .75, .9]).round(1).tolist(), "| state change (interval-censored): q10/25/50/75/90", [q_(mid, s, p) for p in (.1, .25, .5, .75, .9)], "share before the recorded end", round(float(s[mid <= 0].sum()), 3))
# how much of the observed lag is the 15-minute sampling alone: draw the snapshot phase at random for every incident
rng = np.random.default_rng(0); lo, hi = one.lo.values, one.hi.values; mid, s = turnbull(lo, hi); d = rng.choice(mid, 100000, p=s / s.sum()) ; ph = rng.uniform(0, 15, 100000); obs = d + ph; print("model: state change + uniform wait for the next snapshot gives a first bad snapshot at median", round(float(np.median(obs)), 1), "; of this the wait is 7.5 on average, the state change itself", round(float(d.mean()), 1))
# excluded jobs
print("not in the near set:", {k: int(v) for k, v in pd.cut(L[~L.i.isin(near.i)].hi, [-1e9, -60, -15, 45, 360, 1e9]).value_counts(sort=False).items()}, "no onset", int(L.hi.isna().sum()))
