"""Experiment 6b: jobs on the node at each retired-page alert. End time, state, and whether anything was left to protect."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from common import *
S = pd.read_parquet("/tmp/work/page_rises.parquet"); z_ = np.load("/tmp/work/jobs.npz", allow_pickle=True); print({k: (z_[k].shape, z_[k].dtype) for k in z_.files})
job, node, a, e, s, nn = (z_[k] for k in ("job", "node", "a", "e", "s", "nn")); NAMES = {i: x for i, x in enumerate(z_["states"])} if "states" in z_.files else {}
print(NAMES, pd.Series(s).value_counts().to_dict())
off = np.searchsorted(node, np.arange(1001)); rows = []
for i, x in S.iterrows():
    lo, hi = off[x.node], off[x.node + 1]; A, E, SS, JJ, NN = a[lo:hi], e[lo:hi], s[lo:hi], job[lo:hi], nn[lo:hi]
    c = (x.t + t0 + 1) * 900; ev = (x.t + x.to_event // 15 + t0) * 900 if x.to_event > 0 else np.nan
    run = np.flatnonzero((A < c) & (E > c)); ended = np.flatnonzero((E <= c) & (E > c - 900))
    later = np.flatnonzero(A >= c); nx = A[later].min() if len(later) else np.nan
    r = anom[row[x.node]]; k = x.t + x.to_event // 15; L = 0
    while x.to_event > 0 and k + L < T and (r[k + L] or not obs[row[x.node], k + L]): L += 1
    rows.append(dict(node=x.node, utc=x.utc, alert=x.alert, timely=x.timely, to_event=x.to_event, run=len(run), job=",".join(str(JJ[j]) for j in run), nn=",".join(str(NN[j]) for j in run), state=",".join(str(SS[j]) for j in run),
        started_h=",".join(f"{(c - A[j]) / 3600:.1f}" for j in run), end_after_alert_min=",".join(f"{(E[j] - c) / 60:.0f}" for j in run), end_after_event_min=",".join(f"{(E[j] - ev) / 60:.0f}" for j in run), ended_just_before=len(ended), next_job_h=(nx - c) / 3600, label_h=L / 4))
D = pd.DataFrame(rows); D.to_parquet("/tmp/work/page_jobs.parquet"); pd.set_option("display.width", 250); print(D.to_string())
M = months(); print(M.columns.tolist()); print(M.head(3).to_string())
