"""Priority 1b and 2. Every NODE_FAIL job against the raw 15-minute snapshots of the scheduler check, all 985 nodes, no matching window.
For each node of the job: the outage nearest to the recorded end. Onset bounds: (last ok snapshot, first bad snapshot], both relative to the end, in minutes."""
import re, json, numpy as np, pandas as pd
S = np.load("/tmp/work/raw_state.npy"); T = S.shape[1]; t0 = int(np.load("/tmp/pkg/repo/results/cache_main.npz")["t0"])
D = pd.read_parquet("/tmp/work/nf_raw_all.parquet"); sec = lambda c: D[c].astype("datetime64[ms, UTC]").astype("int64") // 1000
D["a"], D["e"], D["sub"] = sec("start_time"), sec("end_time"), sec("submit_time"); D["ms"] = D.end_time.astype("datetime64[ms, UTC]").astype("int64") % 1000
n0 = len(D); D = D.drop_duplicates(["job_id", "a", "e"]).reset_index(drop=True); print("rows", n0, "unique job runs", len(D), "end times with sub-second part", int((D.ms > 0).sum()), "end before start", int((D.e <= D.a).sum()))
D["N"] = [np.array(re.findall(r"\d+", x), int) for x in D.nodes]; W = 96  # one day of snapshots on each side
def onset(n, e, W=W):
    """nearest outage onset to e on node n: (lower, upper] bound in minutes relative to e; state at the last snapshot before e."""
    k = e // 900 - t0
    if n >= 1000 or k < W or k + W + 1 >= T: return None
    s = S[n]; w = s[k - W:k + W + 1]
    if (w >= 0).mean() < .5: return None
    c = []
    if s[k] > 0:                                   # the snapshot at or before the end is already bad: walk back to the start of this outage
        i = k
        while i > 0 and s[i - 1] != 0 and k - i < 5000: i -= 1
        c.append((i - 1, i))
    j = k + 1; last = k if s[k] == 0 else None     # first onset after the end
    if s[k] <= 0:
        i = k
        while i >= k - W and s[i] < 0: i -= 1
        last = i if s[i] == 0 else None
        while j <= k + W and s[j] <= 0:
            if s[j] == 0: last = j
            j += 1
        if j <= k + W and last is not None: c.append((last, j))
    if not c: return (np.nan, np.nan, int(s[k]))
    lo, hi = c[0]; return ((lo + t0) * 900 - e) / 60, ((hi + t0) * 900 - e) / 60, int(s[k])
R = []
for i, r in D.iterrows():
    v = [(n,) + o for n in r.N if (o := onset(n, r.e)) is not None]
    x = [q for q in v if np.isfinite(q[2])]; b = min(x, key=lambda q: q[2]) if x else None
    R.append(dict(i=i, job=r.job_id, a=r.a, e=r.e, month=r.month, n=len(r.N), nraw=len(v), nbad=len(x), lo=b[1] if b else np.nan, hi=b[2] if b else np.nan, node=b[0] if b else -1, before=b[3] if b else -9))
L = pd.DataFrame(R); L["run"] = (L.e - L.a) / 60; L.to_parquet("/tmp/work/s1_lag_raw.parquet")
u = L.sort_values("e"); L.loc[u.index, "inc"] = (u.e.diff() > 1800).cumsum()   # ends within 30 minutes of each other form one interruption incident
L["inc"] = L.inc.astype(int); L["isize"] = L.groupby("inc").i.transform("size"); L.to_parquet("/tmp/work/s1_lag_raw.parquet")
print("jobs", len(L), "incidents (30-min chain of end times)", L.inc.nunique(), "sizes", L.groupby("inc").size().sort_values(ascending=False).head(12).tolist())
print("jobs with raw snapshots on some node", int((L.nraw > 0).sum()), "| no raw record", int((L.nraw == 0).sum()), L[L.nraw == 0].month.value_counts().to_dict())
q = L[L.nraw > 0]; print("no outage onset within 24 h after, and not bad before:", int(q.hi.isna().sum()))
bins = [-1e9, -1440, -360, -60, -15, 0, 15, 30, 45, 60, 135, 360, 1441]; print("first bad snapshot minus recorded end, minutes:"); print(pd.DataFrame(dict(jobs=pd.cut(q.hi, bins).value_counts(sort=False), incidents=q.groupby(pd.cut(q.hi, bins), observed=False).inc.nunique())).to_string())
