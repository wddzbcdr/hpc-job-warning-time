"""Was the node alive before the label turned? For every new node event of the released cache in one month: the heartbeat gap (>5 min) that covers the event time or ends within 15 min before it.
Output per event: start and end of the gap relative to the event time (minutes), boot after it, and a placebo at the same clock time one day earlier on nodes that were ok. usage: s2_events_life.py YY-MM"""
import sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa
m = sys.argv[1]; z = np.load("/tmp/pkg/repo/results/cache_main.npz"); t0 = int(z["t0"]); E = pd.DataFrame(z["events"], columns=["node", "k", "sh"]); E["t"] = (E.k + t0) * 900
a = int(pd.Timestamp("20" + m + "-01", tz="UTC").timestamp()); b = int((pd.Timestamp("20" + m + "-01", tz="UTC") + pd.offsets.MonthBegin(1)).timestamp()); E = E[(E.t >= a) & (E.t < b)].copy(); need = np.zeros(2000, bool); need[E.node.values] = 1
f = glob.glob(f"/tmp/work/sysraw/{m}/**/metric=boottime/a_0.parquet", recursive=True) or glob.glob(f"/tmp/work/sysraw/{m}/year_month={m}/plugin=ganglia_pub/metric=boottime/a_0.parquet"); p = pq.ParquetFile(f[0], read_dictionary=["node"]); N, TT, V = [], [], []
for i in range(p.metadata.num_row_groups):
    t = p.read_row_group(i, columns=["timestamp", "value", "node"]); d = t["node"].combine_chunks(); d = d.chunk(0) if isinstance(d, pa.ChunkedArray) else d; lut = np.array([int(x) if str(x).isdigit() and int(x) < 2000 else 1999 for x in d.dictionary.to_pylist()]); nd = lut[d.indices.to_numpy(zero_copy_only=False)]; ok = need[nd]
    N.append(nd[ok].astype("i2")); TT.append((t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False)[ok] // 1000).astype("i8")); V.append(np.asarray(t["value"].combine_chunks().to_numpy(zero_copy_only=False), float)[ok])
N, TT, V = map(np.concatenate, (N, TT, V)); o = np.lexsort((TT, N)); N, TT, V = N[o], TT[o], V[o]; st = np.searchsorted(N, np.arange(2001)); O = []
def gap(n, x):
    t = TT[st[n]:st[n + 1]]; v = V[st[n]:st[n + 1]]
    if len(t) < 100: return None
    lo, hi = np.searchsorted(t, [x - 6 * 3600, x + 6 * 3600]); w = t[max(lo - 1, 0):hi + 1]
    if len(w) == 0 or w[0] > x - 3600: return None
    if t[-1] < x and x - t[-1] < 6 * 3600 and x - t[-1] > 300: return (t[-1] - x) / 60, np.inf, np.nan
    d = np.diff(w); s = np.flatnonzero(d > 300); g0, g1 = w[s] - x, w[s + 1] - x; c = np.flatnonzero((g0 <= 0) & (g1 >= -900))
    if not len(c): return np.nan, np.nan, np.nan
    q = c[-1]; j = np.searchsorted(t, x + g1[q]); u = v[j:j + 4]; bt = u.max() - x if len(u) else np.nan; return g0[q] / 60, g1[q] / 60, bt / 60 if bt == bt and bt > g0[q] - 120 else np.nan
for n, k, sh, t in E[["node", "k", "sh", "t"]].values:
    g = gap(n, t); q = gap(n, t - 86400); O.append((n, k, sh, g is not None) + (g or (np.nan,) * 3) + (q is not None, q[0] if q else np.nan))
X = pd.DataFrame(O, columns="node k shared hb sil back boot phb psil".split()); X.to_parquet(f"/tmp/work/s2_life_{m}.parquet"); h = X[X.hb]; print(m, "events", len(X), "with heartbeat", len(h), "silent before the label", round(h.sil.notna().mean(), 3), "placebo", round(X[X.phb].psil.notna().mean(), 3), "median silence before the label", round(-h.sil.median(), 1), flush=True)
