"""Three clocks with a stricter definition and placebos.
Failing node: a node of the job whose raw check turned bad between -15 and +45 min of the recorded end (last snapshot before was ok).
Silence that belongs to the end: a heartbeat gap > 5 min [a, b] with a <= end and b >= end - 2 min (the node is silent when the job is recorded as ended, or has just come back after a reboot).
Placebo: the same nodes and definition at the same clock time 1, 2 and 7 days earlier and later, on nodes that were ok then."""
import re, json, numpy as np, pandas as pd
S = np.load("/tmp/work/raw_state.npy"); t0 = int(np.load("/tmp/pkg/repo/results/cache_main.npz")["t0"]); T = S.shape[1]
L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); D = pd.read_parquet("/tmp/work/nf_raw_all.parquet").drop_duplicates(["job_id", "start_time", "end_time"]).reset_index(drop=True)
L["N"] = [np.array(re.findall(r"\d+", x), int) for x in D.nodes]
def bad_onset(n, e):
    k = e // 900 - t0
    if n >= 1000 or k < 2 or k + 4 >= T: return np.nan
    for j in range(k - 0, k + 4):                 # snapshots from the one at or before the end to 45 min after
        if S[n, j] > 0:
            p = j - 1
            while p > j - 5 and S[n, p] < 0: p -= 1
            return ((t0 + j) * 900 - e) / 60 if S[n, p] == 0 else np.nan
    return np.nan
def gap(t, v, x):
    lo, hi = np.searchsorted(t, [x - 7200, x + 7200]); w = t[max(lo - 1, 0):hi + 1]
    if len(w) < 3 or w[0] > x - 1800: return None
    d = np.diff(w); s = np.flatnonzero(d > 300); a, b = w[s] - x, w[s + 1] - x; c = np.flatnonzero((a <= 0) & (b >= -120))
    if not len(c):
        if hi >= len(t) and t[-1] <= x and x - t[-1] < 7200 and x - t[-1] > 300: return (t[-1] - x) / 60, np.inf, np.nan
        return (np.nan, np.nan, np.nan)
    z = c[0]; j = np.searchsorted(t, x + b[z]); q = v[j:j + 4]; bt = q.max() - x if len(q) else np.nan
    return a[z] / 60, b[z] / 60, bt / 60 if bt == bt and bt > a[z] - 120 else np.nan
O, Pb = [], []
for m, g in L.groupby("month"):
    try: A = pd.read_parquet(f"/tmp/work/hb_boottime_{m}.parquet")
    except FileNotFoundError: continue
    G = {n: (x.t.values, x.v.values) for n, x in A.groupby("node")}
    for i, r in g.iterrows():
        f = [(n, bad_onset(n, r.e)) for n in r.N]; f = [(n, h) for n, h in f if h == h]
        for n, h in f:
            if n not in G: O.append((i, r.inc, n, len(r.N), len(f), h, False, np.nan, np.nan, np.nan)); continue
            z = gap(*G[n], r.e); O.append((i, r.inc, n, len(r.N), len(f), h, z is not None) + (z if z else (np.nan,) * 3))
            for dd in (-7, -2, -1, 1, 2, 7):
                x = r.e + dd * 86400; k = x // 900 - t0
                if 0 < k < T - 1 and S[n, k] == 0 and S[n, k + 1] == 0 and (y := gap(*G[n], x)): Pb.append((i, r.inc, n, dd, y[0]))
X = pd.DataFrame(O, columns="i inc node nn nfail lab hb sil back boot".split()); B = pd.DataFrame(Pb, columns="i inc node dd sil".split()); X.to_parquet("/tmp/work/s1_failing_nodes.parquet"); h = X[X.hb]
print("jobs with a failing node", X.i.nunique(), "| with heartbeat", h.i.nunique(), "incidents", h.inc.nunique()); print("failing node silent at the recorded end:", round(h.sil.notna().mean(), 3), "of job-nodes; per incident any", round(h.groupby("inc").sil.apply(lambda x: x.notna().any()).mean(), 3)); print("placebo, same nodes other days:", round(B.sil.notna().mean(), 4), "of", len(B), "; per incident", round(B.groupby("inc").sil.apply(lambda x: x.notna().mean()).mean(), 4))
q = lambda x: np.nanquantile(x, [.1, .25, .5, .75, .9]).round(1).tolist()
j = h.groupby("i").agg(inc=("inc", "first"), sil=("sil", "min"), lab=("lab", "min"), boot=("boot", "min"), back=("back", "min"), nn=("nn", "first")).reset_index(); one = j.groupby("inc").agg(jobs=("i", "size"), sil=("sil", "median"), lab=("lab", "median"), boot=("boot", "median"), back=("back", "median")); s = one[one.sil.notna()]; js = j[j.sil.notna()]
print("INCIDENTS", len(s), "of", len(one), "| S->E", q(-s.sil), "| E->L", q(s.lab), "| S->L", q(s.lab - s.sil)); print("JOBS     ", len(js), "of", len(j), "| S->E", q(-js.sil), "| E->L", q(js.lab), "| S->L", q(js.lab - js.sil)); print("incidents whose failing node stayed alive: E->L", q(one[one.sil.isna()].lab), len(one[one.sil.isna()]))
print("S->E incidents:", pd.cut(-s.sil, [-.1, 4, 6, 8, 10, 12, 15, 20, 30, 45, 60, 121]).value_counts(sort=False).to_dict()); rb = s[(s.back < 2)]; print("node already back (reboot) at the recorded end:", len(rb), "S->E", q(-rb.sil), "| still silent:", len(s) - len(rb), "S->E", q(-s[s.back >= 2].sil))
j.to_parquet("/tmp/work/s1_jobs_clocks.parquet"); one.to_parquet("/tmp/work/s1_inc_clocks.parquet")
for l in (5, 15, 30, 45, 60, 75, 90): d = l - (s.lab - s.sil); print("nominal lead to the label", l, "min: node still alive at the alert, share of incidents", round((d > 0).mean(), 2), ">=5 min left", round((d >= 5).mean(), 2), ">=15", round((d >= 15).mean(), 2), ">=30", round((d >= 30).mean(), 2), "| recorded end instead of last sign of life, >=30:", round((l - s.lab >= 30).mean(), 2))
