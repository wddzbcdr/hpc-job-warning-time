"""The three clocks of an interruption, over all months: S last sign of life of a node of the job (one-minute heartbeat), E recorded job end, L first bad snapshot.
A node 'went silent' if its heartbeat has a gap of more than 5 minutes that covers the recorded end or starts/ends within 15 minutes of it; the job's S is the earliest such gap start within 60 minutes before the end.
usage: s1_clocks.py"""
import glob, re, json, numpy as np, pandas as pd
L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); D = pd.read_parquet("/tmp/work/nf_raw_all.parquet").drop_duplicates(["job_id", "start_time", "end_time"]).reset_index(drop=True)
L["N"] = [np.array(re.findall(r"\d+", x), int) for x in D.nodes]; O = []; miss = []
for m, g in L.groupby("month"):
    try: A = pd.read_parquet(f"/tmp/work/hb_boottime_{m}.parquet")
    except FileNotFoundError: miss.append(m); continue
    G = {n: (x.t.values, x.v.values) for n, x in A.groupby("node")}
    for i, r in g.iterrows():
        for n in r.N:
            if n not in G: O.append(dict(i=i, node=n, hb=False)); continue
            t, v = G[n]; lo, hi = np.searchsorted(t, [r.e - 7200, r.e + 7200]); w = t[max(lo - 1, 0):hi + 1]; vv = v[max(lo - 1, 0):hi + 1]
            if len(w) < 3: O.append(dict(i=i, node=n, hb=False)); continue
            d = np.diff(w); s = np.flatnonzero(d > 300); a, b = w[s] - r.e, w[s + 1] - r.e       # silent from a to b, seconds relative to the recorded end
            c = np.flatnonzero((a <= 900) & (b >= -900) & (a >= -3600)); z = c[0] if len(c) else -1
            if hi >= len(t) and t[-1] < r.e + 900 and z < 0 and t[-1] - r.e > -3600: a, b, z = np.r_[a, t[-1] - r.e], np.r_[b, np.inf], len(a)   # silent until the end of the month
            boot = np.nan
            if z >= 0 and np.isfinite(b[z]):
                j = np.searchsorted(t, r.e + b[z]); x = v[j:j + 4]; boot = x.max() - r.e if len(x) and x.max() > r.e + a[z] - 120 else np.nan
            O.append(dict(i=i, node=n, hb=True, sil=a[z] / 60 if z >= 0 else np.nan, back=b[z] / 60 if z >= 0 else np.nan, boot=boot / 60))
X = pd.DataFrame(O); X.to_parquet("/tmp/work/s1_clocks_nodes.parquet"); print("months without heartbeat file:", miss)
h = X[X.hb.astype(bool)]; J = L[["i", "inc", "month", "n", "run", "e", "hi", "lo"]].join(h.groupby("i").agg(nhb=("node", "size"), nsil=("sil", "count"), sil=("sil", "min"), silmed=("sil", "median"), back=("back", "min"), boot=("boot", "min")))
J.to_parquet("/tmp/work/s1_clocks.parquet"); k = J[J.nhb.notna()]; print("jobs with a heartbeat", len(k), "incidents", k.inc.nunique(), "| at least one node silent", int((k.nsil > 0).sum()), "jobs", k[k.nsil > 0].inc.nunique(), "incidents")
one = k.groupby("inc").agg(jobs=("i", "size"), sil=("sil", "median"), hi=("hi", "median"), back=("back", "median"), boot=("boot", "median"), month=("month", "first")); s = one[one.sil.notna()]
qq = lambda x: np.nanquantile(x, [.1, .25, .5, .75, .9]).round(1).tolist()
print("per incident, silent before the recorded end (min):", len(s), qq(-s.sil), "| recorded end -> first bad snapshot", qq(s.hi[(s.hi > -15) & (s.hi < 45)]), "| last sign of life -> first bad snapshot", qq((s.hi - s.sil)[(s.hi > -15) & (s.hi < 45)]))
y = k[k.sil.notna()]; print("per job:", len(y), qq(-y.sil), "| end -> label", qq(y.hi[(y.hi > -15) & (y.hi < 45)]), "| silence -> label", qq((y.hi - y.sil)[(y.hi > -15) & (y.hi < 45)]))
print("silence start relative to end, incidents, histogram:"); print(pd.cut(s.sil, [-60, -45, -30, -20, -15, -12, -10, -8, -6, -4, -2, 0, 2, 5, 15]).value_counts(sort=False).to_string())
one.to_parquet("/tmp/work/s1_clocks_inc.parquet")
