"""Learned models of Mira and Theta under the final tests, for the main inputs or for models trained without the requested time.

A warning reaches every job on its unit (Mira: node board; Theta: blade of four nodes). Hits, checkpoints and savings come from
the replay engine with the real units, expected numbers from the library. The rules compete with the models, as in the paper.
usage: ad1_models_final.py mira|theta SCORES_DIR OCC_DIR OUT.csv"""
import json
import sys

sys.path.insert(0, "/mnt/project-files/paper2/code")
from replay_engine import *
from settings import TABLES, hours, read

SYS, DIR, OCC, OUT = sys.argv[1:5]
W, B, DAY = jc.Window(), (.1, .25, .5, 1, 2, 5), 86400.
E = Replay(f"{OCC}/occ_{SYS}{'b' if SYS == 'theta' else ''}.npz", SYS)
RULES = Replay(f"{OCC}/occ_theta.npz", SYS) if SYS == "theta" else E          # rules warn about single nodes
m = json.load(open(f"{TABLES}{SYS}_meta.json"))
t0, t1, cut, N = m["t0"], m["t1"], m["cut"], int(m["n_units"])
c30 = t0 + .3 * (t1 - t0)
L = read(SYS + "_losses").sort_values("S", ignore_index=True)
L["inc"] = jc.incidents(L.S.values)
first, last = L[(L.S >= c30) & (L.S < cut)], L[(L.S >= cut) & (L.S < t1)]
H = 60. * hours(SYS)
q = np.load(f"/tmp/work/learn/{SYS}_in.npz")
base = float(q["base"])
z = np.load(f"{DIR}/{SYS}_scores.npz")
NAMES = sorted({k.split("|")[1] for k in z.files if k.startswith("top|")})


def threshold(x, b, days):
    """lowest score within the budget; the rate counts hours with at least one unit above it"""
    mx = pd.Series(x[:, 2]).groupby(x[:, 0]).max()
    u, T = np.sort(mx.unique()), mx.index.values * 3600.
    lo, hi = 0, len(u)
    while lo < hi:
        c = (lo + hi) // 2
        if jc.notifications(T[mx.values >= u[c]], W) <= b * days:
            hi = c
        else:
            lo = c + 1
    return u[lo] if lo < len(u) else np.inf


def warnings(x, s):
    x = x[x[:, 2] >= s]
    return jc.thin(pd.DataFrame(dict(t=base + x[:, 0] * 3600, unit=x[:, 1].astype(int))), W)


def judge(engine, g, losses):
    if not len(g):
        return dict(hits=0, jobs=0, expected=0., p=1., notifications=0, alerts=0, checkpoints=0, saved=0., saved_low=0., saved_high=0., spent=0.)
    engine.losses(losses, H)
    engine.events(pd.DataFrame(dict(unit=[], S=[])), 90, 15)
    r = engine.run(g.t.values, g.unit.values, np.arange(len(g)), None, 1, 0, 0).iloc[0]
    lam = jc.evidence(g, losses, N, W, pd.DataFrame(dict(t=[], job=[], nodes=[])))["expected"]
    y, s = r.saved, max(r.sq, 1e-12)
    low = s / (2 * y) * chi2.ppf(.05, 2 * y * y / s) if y > 0 else 0.
    return dict(hits=int(r.hits), jobs=int(r.jobs), expected=lam, p=poisson.sf(r.hits - 1, lam) if r.hits else 1., notifications=jc.notifications(g.t.values, W),
                alerts=len(g), checkpoints=int(r.checkpoints), saved=y, saved_low=low, saved_high=np.inf, spent=r.spent)


seen, later, rate = {}, {}, {}
for k, g in read(SYS + "_alerts").groupby("rule"):
    a = g[(g.t >= t0) & (g.t < cut)]
    rate[k] = jc.notifications(a.t.values, W) / ((cut - t0) / DAY)
    if len(a) and rate[k] <= max(B):
        seen[k], later[k] = judge(RULES, a[a.t >= c30], first), g[(g.t >= cut) & (g.t < t1)]
rules = list(seen)
for seed in (0, 1, 2):
    for nm in NAMES:
        cv, f0, f1 = (z[f"top|{nm}|{seed}|{k}"] for k in ("cv|0", "fin|0", "fin|1"))
        for b in B:
            a, c = (threshold(x, b, (cut - c30) / DAY) for x in (cv, f0))
            k = f"model {nm}|{seed}|{b:g}"
            seen[k], later[k] = judge(E, warnings(cv, a), first), warnings(f1, c)
T = pd.DataFrame(seen).T
rows = []
for seed in (0, 1, 2):
    for b in B:
        for what, ks in (("models", []), ("models and rules", [k for k in rules if rate[k] <= b])):
            ks = [f"model {nm}|{seed}|{b:g}" for nm in NAMES] + ks
            t = T.loc[ks]
            chance = t[["hits", "jobs", "expected", "p", "notifications"]]
            for std, k in (("jobs", jc.choose(chance, family=1)[0]), ("test 1", jc.choose(chance)[0]), ("tests 1 and 2", jc.choose(t)[0])):
                r = judge(E if (k or "").startswith("model") else RULES, later[k], last) if k else {}
                rows.append(dict(system=SYS, candidates=what, seed=seed, budget=b, K=len(ks), standard=std, pick=k or "none",
                                 **{f"later_{x}": r.get(x, 0) for x in ("hits", "expected", "saved", "spent")}))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
best = T[T.index.str.startswith("model")].assign(late=lambda d: [judge(E, later[k], last) for k in d.index])
best["later_hits"], best["later_expected"] = [x["hits"] for x in best.late], [x["expected"] for x in best.late]
best.drop(columns="late").to_csv(OUT.replace(".csv", "_models.csv"))
print(R.groupby(["candidates", "standard"], sort=False).agg(choices=("pick", "size"), deployed=("pick", lambda v: (v != "none").sum()),
      model=("pick", lambda v: v.str.startswith("model").sum()), later=("later_hits", "sum"), expected=("later_expected", "sum")).round(2).to_string())
print(best.drop(columns="late").astype(float).sort_values("p").round(3).head(6).to_string())
print("largest share of later incidents that a model warns in time", round(best.later_hits.max() / last.inc.nunique(), 4), "expected there", round(best.later_expected[best.later_hits.idxmax()] / last.inc.nunique(), 4))
