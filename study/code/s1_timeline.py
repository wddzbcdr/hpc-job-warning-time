"""Timeline of an interruption at one-minute resolution: last sign of life of the node, recorded job end, first bad snapshot, reboot.
usage: s1_timeline.py YY-MM [YY-MM ...]"""
import sys, re, numpy as np, pandas as pd
L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); D = pd.read_parquet("/tmp/work/nf_raw_all.parquet").drop_duplicates(["job_id", "start_time", "end_time"]).reset_index(drop=True)
L["N"] = [np.array(re.findall(r"\d+", x), int) for x in D.nodes]; S = np.load("/tmp/work/raw_state.npy"); t0 = int(np.load("/tmp/pkg/repo/results/cache_main.npz")["t0"]); O = []
for m in sys.argv[1:]:
    A = pd.read_parquet(f"/tmp/work/hb_boottime_{m}.parquet"); G = {n: (g.t.values, g.v.values) for n, g in A.groupby("node")}
    for i, r in L[L.month == m].iterrows():
        for n in r.N:
            if n not in G: continue
            t, v = G[n]; j = np.searchsorted(t, r.e, "right"); 
            if j == 0: continue
            prev = t[j - 1]; nxt = t[j] if j < len(t) else np.nan; w = slice(max(0, j - 1), min(len(t), j + 2000)); tt = t[w]; gp = np.diff(tt); b = np.flatnonzero(gp > 300)
            # first silence of more than 5 minutes that starts between one hour before and one hour after the recorded end
            lo = np.searchsorted(t, r.e - 3600); hi = np.searchsorted(t, r.e + 3600); d = np.diff(t[lo:hi + 1]); s = np.flatnonzero(d > 300); q = lo + s[-1] if len(s) and False else (lo + s[0] if len(s) else -1)
            # the silence that covers or directly follows the end is the relevant one: choose the one whose interval is nearest to the end
            if len(s): c = lo + s; dist = np.where((t[c] <= r.e) & (t[c + 1] > r.e), 0, np.minimum(abs(t[c] - r.e), abs(t[c + 1] - r.e))); q = c[np.argmin(dist)]
            k = r.e // 900 - t0; bad = np.flatnonzero(S[n, k:k + 97] > 0) if n < 1000 else []; vb = v[j - 1]; va = v[min(j + 5, len(v) - 1)]
            bt = v[q + 1:q + 4].max() if q >= 0 and q + 1 < len(v) else np.nan
            O.append(dict(month=m, i=i, inc=r.inc, node=n, e=r.e, n=len(r.N), run=r.run, last_seen=(prev - r.e) / 60, next_seen=(nxt - r.e) / 60, sil_start=(t[q] - r.e) / 60 if q >= 0 else np.nan, sil_end=(t[q + 1] - r.e) / 60 if q >= 0 and q + 1 < len(t) else np.nan, boot=(bt - r.e) / 60 if np.isfinite(bt) and bt > t[q] - 60 else np.nan, bad=((t0 + k + bad[0]) * 900 - r.e) / 60 if len(bad) else np.nan))
X = pd.DataFrame(O); X.to_parquet("/tmp/work/s1_timeline_" + "_".join(sys.argv[1:]) + ".parquet")
print("job-nodes", len(X), "jobs", X.i.nunique(), "incidents", X.inc.nunique()); cov = X.sil_start.notna() & (X.sil_start <= 1.5); print("node silent across the recorded end", round(cov.mean(), 3), "| never silent within an hour", round(X.sil_start.isna().mean(), 3))
# one row per incident and node group: the node that explains the failure is the one that went silent or bad
for inc, g in X.groupby("inc"):
    b = g[g.bad.notna()]; print(f"inc {inc:3d} jobs {g.i.nunique():3d} job-nodes {len(g):4d} bad within 24h {len(b):4d} | silence starts q10/50/90 {np.nanquantile(g.sil_start, [.1, .5, .9]).round(1).tolist() if g.sil_start.notna().any() else None} ends {np.nanmedian(g.sil_end).round(1) if g.sil_end.notna().any() else None} n {int(g.sil_start.notna().sum())} | boot med {np.nanmedian(g.boot).round(1) if g.boot.notna().any() else None} n {int(g.boot.notna().sum())} | first bad snapshot med {np.nanmedian(g.bad).round(1) if len(b) else None}")
