"""Priorities 2 and 3. One flow from the 859 NODE_FAIL job runs to the ones that an alert could protect, and the earlier counts 855, 515, 600, 138 on the same base."""
import re, json, sys; sys.path.insert(0, "/tmp/work/code")
from common import *
L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); D = pd.read_parquet("/tmp/work/nf_raw_all.parquet").drop_duplicates(["job_id", "start_time", "end_time"]).reset_index(drop=True)
L["N"] = [np.array(re.findall(r"\d+", x), int) if isinstance(x, str) else np.array([], int) for x in D.nodes]; L["user"] = D.user_id.values
X = pd.read_parquet("/tmp/work/s1_failing_nodes.parquet"); L["k"] = L.e // 900 - t0
ok = lambda k: (k > 4) & (k < T - 10)
# earlier counts, on this base
base = L.copy(); base["valid"] = [((n < 1000) & (n >= 0)).any() for n in base.N]
base["dupkey"] = base.duplicated(["job", "a"]); base["lab_nodes"] = [int((row[n[n < 1000]] >= 0).sum()) for n in base.N]; base["nn"] = [len(n) for n in base.N]
def cov(r):
    k = r.k; w = slice(max(k - 1, 0), k + 5); return sum(1 for n in r.N if n < 1000 and row[n] >= 0 and obs[row[n], w].sum() >= 3)
base["covn"] = [cov(r) for r in base.itertuples()]; base["p515"] = (base.covn == base.nn) & (base.nn > 0)
def new600(r):
    if not (4 < r.k < T - 10): return np.nan
    v = []
    for n in r.N:
        if n >= 1000 or row[n] < 0: continue
        q = row[n]
        if anom[q, r.k - 2]: continue
        w = np.flatnonzero(anom[q, r.k - 1:r.k + 9])
        if len(w): v.append(((w[0] + r.k - 1 + t0) * 900 - r.e) / 60)
    return min(v) if v else np.nan
base["lag600"] = [new600(r) for r in base.itertuples()]
print("job runs", len(base), "| duplicate job id + start", int(base.dupkey.sum()), "| no node list", int((base.nn == 0).sum()), "| node ids >= 1000 only", int((~base.valid & (base.nn > 0)).sum()))
print("with a labelled node", int((base.lab_nodes > 0).sum()), "| every node labelled around the end (the paper's 515)", int(base.p515.sum()), "| new label onset within -15..+135 min (the 600)", int(base.lag600.notna().sum()))
lab = base[base.lab_nodes > 0]; why = lab[lab.lag600.isna()]; print("labelled node but not in the 600:", len(why), "| already anomalous 30 min before on every labelled node", int(sum(all(anom[row[n], r.k - 2] for n in r.N if n < 1000 and row[n] >= 0) for r in why.itertuples() if ok(r.k))), "| of them raw onset 45..360 min", int(((why.hi > 45) & (why.hi <= 360)).sum()), "| never within a day", int(why.hi.isna().sum()), "| raw onset in -15..45 on an unlabelled node", int(((why.hi > -15) & (why.hi <= 45)).sum()))
# failing node (raw, all nodes) and the last sign of life
f = X.sort_values("sil", na_position="last").groupby("i").agg(node=("node", "first"), sil=("sil", "min"), labl=("lab", "min"), hb=("hb", "any"), nfail=("node", "size")); base = base.drop(columns=["node"]).set_index("i").join(f).reset_index()
base["S"] = np.where(base.sil.notna(), base.e + base.sil * 60, np.nan); base["ref"] = np.where(base.S.notna(), base.S, base.e); base["cause"] = np.select([base.sil.notna(), base.labl.notna()], ["silent node", "bad check, node alive or no heartbeat"], "no failing node found")
print("failing node found by the raw check", int(base.labl.notna().sum()), "| and heartbeat lost before the end", int(base.sil.notna().sum())); print(base.cause.value_counts().to_dict())
tb = np.flatnonzero(test); intest = (base.k >= tb[0]) & (base.k <= tb[-1]); base["period"] = np.where(intest, "test period", "before"); WK = np.unique(week[test & scor.any(0)]); base["kept"] = [bool(ok(k) and test[k] and week[k] in WK) for k in base.k]
inc = lambda m: base[m].inc.nunique(); show = lambda nm, m: print(f"{nm:86s} jobs {int(m.sum()):4d}  incidents {inc(m):4d}")
FN = {i: g.node.values for i, g in X.groupby("i")}
def scorable_before(r, x, H, ref):
    """a slot on a failing node that may raise an alert, closes between H and x minutes before ref, after the job started"""
    for n in FN.get(r.i, []):
        q = row[n] if n < 1000 else -1
        if q < 0: continue
        c = np.arange(int((ref - H * 60) // 900 - t0 - 1), int(ref // 900 - t0 + 1)); c = c[(c >= 0) & (c < T)]; close = (c + t0 + 1) * 900; m = (ref - close >= x * 60) & (ref - close <= H * 60) & (close > r.a)
        if (scor[q, c[m]] & test[c[m]]).any(): return True
    return False
m0 = np.ones(len(base), bool); show("all NODE_FAIL job runs", m0); m1 = m0 & intest.values; show("ended in the test period (January 2021 to September 2022)", m1); m2 = m1 & base.labl.notna().values; show("  a failing node is identified by the raw check", m2)
m3 = m2 & np.array([any(n < 1000 and row[n] >= 0 for n in FN.get(i, [])) for i in base.i]); show("  that node has a public label", m3); m4 = m3 & base.kept.values; show("  the week is kept by the replay", m4); out = {}
for x in (5, 15, 30, 60):
    r1 = m4 & ((base.ref - base.a) / 60 >= x).values; r2 = r1 & np.array([scorable_before(r, x, 90, r.ref) for r in base.itertuples()]); r3 = r1 & np.array([scorable_before(r, x, 1440, r.ref) for r in base.itertuples()]); show(f"  X={x:2d}: the job had run for X min before the node was lost", r1); show(f"  X={x:2d}: an alert was possible X to 90 min before the loss", r2); show(f"  X={x:2d}: an alert was possible X min to 24 h before the loss", r3); out[x] = dict(run=[int(r1.sum()), inc(r1)], possible90=[int(r2.sum()), inc(r2)], possible24h=[int(r3.sum()), inc(r3)]); base[f"poss{x}"] = r2
o138 = m1 & np.array([bool(len([1 for n in r.N if n < 1000 and row[n] >= 0 and (lambda c: (scor[row[n], c] & test[c]).any())((lambda c: c[(r.e - (c + t0 + 1) * 900 >= 1800) & (r.e - (c + t0 + 1) * 900 <= 5400) & ((c + t0 + 1) * 900 > r.a)])(np.arange(max((r.e - 5400) // 900 - t0 - 1, 0), min(r.e // 900 - t0 + 1, T))))])) for r in base.itertuples()]); show("the earlier 138: any labelled node, 30 to 90 min before the RECORDED end", o138); base["p138"] = o138
print("overlap of the 138 with the X=30 set measured to the last sign of life:", int((o138 & base.poss30.values).sum()), "of", int(base.poss30.sum()))
base.drop(columns="N").to_parquet("/tmp/work/s3_base.parquet"); json.dump(out, open("/tmp/work/s3_funnel.json", "w"))
