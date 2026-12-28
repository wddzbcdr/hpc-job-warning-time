"""Addendum AH, step 2: GRAAFE measured against the loss of the node, and its warnings at equal notifications.

Reads the scores that aq1_graafe.py wrote (one file per rack) and writes
  racks.csv       AUC against the label, per rack and network
  auc.csv         AUROC of the failing node 15 to 90 minutes before the loss, with the incidents and random windows of b11_eval.py
  curve.csv       score of the failing node by time to the loss, as a percentile of all scores of the block (as b13_time_curve.py)
  after.csv       the same 10 to 30 minutes after the loss against 15 to 90 minutes before it
  budgets.csv     thresholds and notifications
  marconi100_alerts_graafe.parquet, marconi100_alert_jobs_graafe.parquet      warnings in the format of toolkit/examples/m100.py
      set G: the network trained again (thresholds from the block before); set R: the released network, blocks 157 and 158 only,
      thresholds set on these blocks so that every budget is filled (this favours it)
      sets H and S: the same two after the scores of every rack were replaced by their percentile within the rack, because every
      rack has its own network and the scores of two racks have no common scale (note of 11:37 in the addendum)
      set Q: set R without the 20 racks whose released file is a copy (../results/graafe/released_files.csv; note of 13:22)
usage: python3 aq2_graafe_eval.py SCORES_DIR OUT_DIR [racks]      (racks: take only the first racks, to try the program)
"""
import glob
import json
import sys

sys.path[:0] = ["/tmp/work/code", "/mnt/project-files/paper2/toolkit"]
import jobclock as jc
import numpy as np
import pandas as pd
from common import T, block, nodes, row, scor, t0
from numba import njit

IN, OUT = sys.argv[1], sys.argv[2]
W, TABLES = "/tmp/work/", "/mnt/project-files/paper2/data/tables/"
BUDGETS, FOLDS = (0.1, 0.25, 0.5, 1, 2, 5), range(153, 159)
TRAINED = {153: 152, 154: 153, 155: 153, 156: 155, 157: 156, 158: 156}                 # test block: the network trained before this block
COLUMN = {152: 2, 153: 3, 155: 4, 156: 5}
rng = np.random.default_rng(0)
close = lambda t: (np.asarray(t) + t0 + 1) * 900.0
say = lambda *x: print(*x, flush=True)

# ---------------------------------------------------------------- label AUC, which order of the columns the released weights expect
info = pd.DataFrame([json.loads(x) for x in open(f"{IN}/info.jsonl")]).drop_duplicates("rack", keep="last").sort_values("rack")
R = pd.DataFrame({"rack": info["rack"], "nodes": info.nodes, "rows": info.rows})
for k in ("g24_sorted", "g24_seen"):
    for c in ("theirs", "all", "normal"):
        R[f"{k}_{c}"] = [d[c] for d in info[k]]
R["state_theirs"], R["state_all"] = [d["theirs"] for d in info.state], [d["all"] for d in info.state]
for f in COLUMN:
    for c in ("auc_all", "auc_normal", "state", "epochs"):
        R[f"g6_{f}_{c}"] = [d[c] for d in info[f"g6_{f}"]]
shared = set(pd.read_csv("/mnt/project-files/paper2/results/graafe/released_files.csv").dropna(subset="same_as")["rack"])      # racks whose released file is a copy
R["shares_a_file"] = R["rack"].isin(shared)
R["train_end"], R["train_end_block"] = info.train_end, block[np.minimum(info.train_end, T - 1)]
R.to_csv(f"{OUT}/racks.csv", index=False)
released = 1 if R.g24_seen_theirs.median() > R.g24_sorted_theirs.median() else 0
say("racks", len(R), "released network, authors' rows: median AUC in order of appearance", R.g24_seen_theirs.median(), "sorted", R.g24_sorted_theirs.median(),
    "| current state alone", R.state_theirs.median(), "| nodes normal at the time", R.g24_seen_normal.median(), "| training rows end in block", sorted(R.train_end_block.unique()))

say("released network, only racks with a file of their own: median AUC", R[~R.shares_a_file].g24_seen_theirs.median(), "racks", int((~R.shares_a_file).sum()))

# ---------------------------------------------------------------- scores on one sorted list of (node, slot)
files = sorted(glob.glob(f"{IN}/[0-9]*.npz"))
files = [f for f in files if ".tmp" not in f][:int(sys.argv[3]) if len(sys.argv) > 3 else None]
key, G, V, L24, trained = [], [], [], [], []
end_of_training = info.set_index("rack").train_end                                   # last slot of the authors' training rows
for f in files:
    q = np.load(f)
    r, t, P = row[q["n"].astype(int)], q["t"].astype("i8"), q["P"]
    ok = r >= 0
    r, t, P = r[ok], t[ok], P[ok]
    b = block[t]
    g, v = np.full(len(t), np.nan, "f4"), np.full(len(t), np.nan, "f4")
    for fold, cut in TRAINED.items():
        g[b == fold] = P[b == fold, COLUMN[cut]]
        v[b == fold - 1] = P[b == fold - 1, COLUMN[cut]]
    key.append(r * T + t); G.append(g); V.append(v); L24.append(np.where(b >= 157, P[:, released], np.nan).astype("f4"))
    trained.append(t <= end_of_training[int(f.split("/")[-1][:-4])])
key, G, V, L24, trained = (np.concatenate(x) for x in (key, G, V, L24, trained))
o = np.argsort(key, kind="stable")
key, G, V, L24, trained = key[o], G[o], V[o], L24[o], trained[o]
unit, slot = (key // T).astype("i4"), (key % T).astype("i4")
b_ = block[slot].astype("i2")
main = scor[unit, slot]                                                              # slots on which our predictors were scored too
have = np.unique(unit)
rack = (nodes[unit] // 20).astype("i2")


def by_rack(score, reference):
    """percentile of every score among the reference scores of its rack; the score itself breaks ties beyond the reference"""
    out = np.full(len(score), np.nan)
    for x in np.unique(rack[~np.isnan(score)]):
        m = np.flatnonzero((rack == x) & ~np.isnan(score))
        v = reference[(rack == x) & main]
        v = np.sort(v[~np.isnan(v)])
        out[m] = np.searchsorted(v, score[m], "right") / max(len(v), 1) + 1e-7 * np.clip(score[m], -1e3, 1e3)
    return out


say("racks", len(files), "nodes", len(have), "slots", len(key), "scorable", int(main.sum()), "of", int(scor[have][:, np.isin(block, range(152, 159))].sum()),
    "| scorable slots without sensor data", round(float(np.isnan(G[main & (b_ >= 153)]).mean()), 4))


def find(n, t):
    """position of (node number, slot) in the list, -1 if it was not scored"""
    k = row[np.asarray(n, int)].astype("i8") * T + np.asarray(t, "i8")
    p = np.minimum(np.searchsorted(key, k), len(key) - 1)
    return np.where(key[p] == k, p, -1)


# ---------------------------------------------------------------- AUROC before the loss, as in b11_eval.py
base = pd.read_parquet(W + "s3_base.parquet").set_index("i")
rows = [np.load(f) for f in sorted(glob.glob("/tmp/replay/work/rep/rows/*.npz"))]       # the rows on which our predictors were compared
seen = np.sort(np.concatenate([q["n"].astype("i8") * T + q["t"] for q in rows]))
del rows
want = pd.read_parquet(W + "b8_want.parquet")
k = want.n * T + want.t
want = want[seen[np.minimum(np.searchsorted(seen, k), len(seen) - 1)] == k].copy()
want["p"], want["b"] = find(want.n, want.t), block[want.t]
want = want[np.isin(row[want.n.values], have)]
c = want[want.kind == 3].sort_values(["uid", "t"])
c = c[c.groupby("uid").p.transform("size") == 5]
j = want[(want.kind == 2) & (want.b >= 153)].copy()
j["S"] = base.S.reindex(j.uid).where(lambda s: s.notna(), base.e.reindex(j.uid)).values
j["a"], j["inc"], j["close"] = base.a.reindex(j.uid).values, base.inc.reindex(j.uid).values, close(j.t)
j["d"] = (j.S - j.close) / 60
run = j[(j.close > j.a) & (j.d >= 15) & (j.d <= 90)]


def before_loss(score, blocks, same_rack=False):
    look = lambda p: np.where(p >= 0, score[np.maximum(p, 0)], np.nan)
    windows = {f: look(x.p.values).reshape(-1, 5) for f, x in c.groupby("b") if f in blocks}
    racks = {f: x.n.values[::5] // 20 for f, x in c.groupby("b")}
    out, missing = [], 0
    for (u, n), x in run[run.b.isin(blocks)].groupby(["uid", "n"]):
        z = look(x.p.values)
        if np.isnan(z).all():
            missing += 1
            continue
        w = windows[x.b.iloc[0]][:, :min(len(z), 5)]
        if same_rack:
            w = w[racks[x.b.iloc[0]] == n // 20]
        w = np.nanmax(w[~np.isnan(w).all(1)], axis=1)
        out.append((x.inc.iloc[0], (w < np.nanmax(z)).mean() + .5 * (w == np.nanmax(z)).mean()))
    v = pd.DataFrame(out, columns=["inc", "auc"]).groupby("inc").auc.mean()
    boot = v.values[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return dict(incidents=len(v), nodes=len(out), nodes_without_score=missing, auc=v.mean(), lo=np.quantile(boot, .025), hi=np.quantile(boot, .975)), v


A = {}
A["G6"], g6 = before_loss(G, list(FOLDS))
A["G24"], g24 = before_loss(L24, [157, 158])
A["G6, blocks 157 and 158"], _ = before_loss(G, [157, 158])
A["G6, same rack"], _ = before_loss(G, list(FOLDS), True)
A["G24, same rack"], _ = before_loss(L24, [157, 158], True)
after_training = np.where(trained, np.nan, L24)                                      # the authors' training rows of some racks reach into block 157
A["G24, after its training rows"], _ = before_loss(after_training, [157, 158])
LQ = np.where(np.isin(rack, sorted(shared)), np.nan, L24)                            # only racks with a released file of their own
A["G24, racks with a file of their own"], _ = before_loss(LQ, [157, 158])
A = pd.DataFrame(A).T
A.index.name = "network"
A.to_csv(f"{OUT}/auc.csv")
pd.concat({"G6": g6, "G24": g24}, names=["network"]).to_csv(f"{OUT}/auc_incidents.csv")
say(A.round(3).to_string())

# ---------------------------------------------------------------- score by time to the loss, as in b13_time_curve.py and f1_curve_data.py
F = pd.read_parquet(W + "s1_failing_nodes.parquet")
F = F[F.sil.notna() & (F.node < 1000)]
E = []
for x in F.itertuples():
    r, q = row[x.node], base.loc[x.i]
    if r < 0 or q.period != "test period" or r not in have:
        continue
    S, L = q.e + x.sil * 60, q.e + x.lab * 60
    t = np.arange(int((S - 86400) // 900 - t0), int(L // 900 - t0) + 1)
    t = t[(t >= 0) & (t < T)]
    p = find(np.full(len(t), x.node), t)
    m = p >= 0
    m[m] = main[p[m]]
    E.append(pd.DataFrame(dict(n=x.node, inc=q.inc, p=p[m], d=(close(t[m]) - S) / 60)))
E = pd.concat(E).drop_duplicates(["n", "p"])
E["b"] = b_[E.p.values]
E = E[E.b >= 153].reset_index(drop=True)
for name, score, blocks in (("G", G, FOLDS), ("G24", L24, (157, 158))):
    E[name] = np.nan
    for f in blocks:
        v = score[main & (b_ == f)]
        v = np.sort(v[~np.isnan(v)])
        m = (E.b == f).values
        x = score[E.p.values[m]]
        E.loc[m, name] = np.where(np.isnan(x), np.nan, (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2 / len(v))
E["bin"] = pd.cut(E.d, [-1440, -720, -360, -180, -90, -60, -45, -30, -15, 0, 10, 20, 30])


def mean(v):
    v = v.dropna().values
    if not len(v):
        return np.nan, np.nan, np.nan
    q = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return v.mean(), *np.quantile(q, [.025, .975])


out = []
for bn, g in E.groupby("bin", observed=True):
    r = dict(lo=bn.left, hi=bn.right, mid=(bn.left + bn.right) / 2, incidents=g[g.G.notna()].inc.nunique(), nodes=g[g.G.notna()].n.nunique())
    for name in ("G", "G24"):
        r[name], r[name + "lo"], r[name + "hi"] = mean(g.groupby("inc")[name].mean())
    r["G24_incidents"] = g[g.G24.notna()].inc.nunique()
    out.append(r)
K = pd.DataFrame(out).round(4)
K.to_csv(f"{OUT}/curve.csv", index=False)
say(K.round(3).to_string())
out = []
for name in ("G", "G24"):
    x = {k: E[(E.d >= lo) & (E.d <= hi)].groupby("inc")[name].mean().dropna() for k, (lo, hi) in dict(before=(-90, -15), after=(10, 30)).items()}
    both = (x["after"] - x["before"]).dropna()
    m = mean(both)
    out.append(dict(network=name, before=x["before"].mean(), before_incidents=len(x["before"]), after=x["after"].mean(), after_incidents=len(x["after"]),
                    difference_same_incidents=m[0], lo=m[1], hi=m[2], incidents_with_both=len(both)))
pd.DataFrame(out).to_csv(f"{OUT}/after.csv", index=False)
say(pd.DataFrame(out).round(3).to_string())


# ---------------------------------------------------------------- warnings at equal notifications, as in b6_budget.py and x1_export_m100.py
@njit
def thin(n, t, S=4):
    k = np.zeros(len(n), np.bool_)
    ln, q = -1, -1
    for i in range(len(n)):
        if n[i] != ln:
            ln = n[i]; q = -1
        if t[i] >= q:
            k[i] = True; q = t[i] + S
    return k


@njit
def notifications(n, t, rk, cuts, tmin, tmax, S=4, W=4):
    """for every cut (slots with a rank below it): merged notifications of the whole machine"""
    M = np.zeros(len(cuts), np.int64)
    on = np.zeros(tmax - tmin + 1, np.bool_)
    for ci in range(len(cuts)):
        c = cuts[ci]
        on[:] = False
        ln, q = -1, -1
        for i in range(len(n)):
            if rk[i] >= c:
                continue
            if n[i] != ln:
                ln = n[i]; q = -1
            if t[i] >= q:
                q = t[i] + S; on[t[i] - tmin] = True
        q = -1; m = 0
        for i in range(len(on)):
            if on[i] and i >= q:
                m += 1; q = i + W
        M[ci] = m
    return M


def thresholds(ix, score):
    """the lowest threshold that keeps each budget on these slots"""
    s = np.where(np.isnan(score[ix]), -np.inf, score[ix])
    days = len(np.unique(slot[ix])) / 96
    top = min(400000, len(s) - 1)
    m = s >= np.partition(s, len(s) - top)[len(s) - top]
    ix, s = ix[m], s[m]
    o = np.argsort(-s, kind="stable")
    rk = np.empty(len(o), int)
    rk[o] = np.arange(len(o))
    ss = s[o]
    cuts = np.unique(np.round(np.geomspace(1, len(ss) - 1, 350)).astype(int))
    cuts = np.array([c for c in cuts if ss[c - 1] > ss[c]])
    M = notifications(unit[ix], slot[ix], rk, cuts, int(slot[ix].min()), int(slot[ix].max()))
    ok = [np.flatnonzero(M / days <= b) for b in BUDGETS]
    return [float(ss[cuts[k.max()]]) if len(k) else np.inf for k in ok], days


def warnings(ix, score, th):
    ix = ix[score[ix] > th]                                                          # NaN is never above a threshold
    return ix[thin(unit[ix], slot[ix])] if len(ix) else ix


J, B = [], []


def keep(name, fold, budget, part, ix, th, days):
    J.append(pd.DataFrame(dict(fold=fold, budget=budget, set=name, part=part, block=b_[ix].astype("i8"), unit=unit[ix].astype("i8"), t=close(slot[ix]))))
    B.append(dict(set=name, fold=fold, budget=budget, part=part, threshold=th, warnings=len(ix), notifications=jc.notifications(close(slot[ix])), days=days))


where = {f: np.flatnonzero(main & (b_ == f)) for f in range(152, 159)}
VH, H = np.full(len(key), np.nan), np.full(len(key), np.nan)
for f in FOLDS:                                                                      # the scale of a rack comes from the block that sets the threshold
    ix = b_ == f - 1
    ref = np.where(ix, V, np.nan)
    VH[ix] = by_rack(ref, ref)[ix]
    H[b_ == f] = by_rack(np.where(b_ == f, G, np.nan), ref)[b_ == f]
LH = by_rack(L24, L24)
days = {f: len(np.unique(slot[ix])) / 96 for f, ix in where.items()}
for f in FOLDS:
    end = np.flatnonzero(block == f - 1)[-1]
    before = where[f - 1]
    for name, v, g in (("G", V, G), ("H", VH, H)):
        th, _ = thresholds(before[slot[before] <= end - 9], v)
        for b, x in zip(BUDGETS, th):
            keep(name, f, b, "v", warnings(before, v, x), x, days[f - 1])
            keep(name, f, b, "t", warnings(where[f], g, x), x, days[f])
late = np.flatnonzero(main & (b_ >= 157))
for name, g in (("R", L24), ("S", LH), ("Q", LQ)):
    th, d = thresholds(late, g)
    for b, x in zip(BUDGETS, th):
        keep(name, 157, b, "same", warnings(late, g, x), x, d)
J, B = pd.concat(J, ignore_index=True), pd.DataFrame(B)
B["per_day"] = B.notifications / B.days
B.to_csv(f"{OUT}/budgets.csv", index=False)
say(B.pivot_table(index=["set", "part", "fold"], columns="budget", values="per_day").round(2).to_string())
J.to_parquet(f"{OUT}/marconi100_alerts_graafe.parquet")
index = jc.JobIndex(pd.read_parquet(TABLES + "marconi100_job_rows.parquet"))
p = pd.concat([index.at(g).assign(unit=u) for u, g in J[["unit", "t"]].drop_duplicates().groupby("unit")])[["unit", "t", "job", "nodes"]]
p.sort_values(["unit", "t", "job"]).reset_index(drop=True).to_parquet(f"{OUT}/marconi100_alert_jobs_graafe.parquet")
say("warnings", len(J), "pairs of a warning and a job", len(p))
