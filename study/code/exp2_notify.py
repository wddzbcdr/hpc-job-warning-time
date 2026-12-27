"""Experiment 2: operator-side cost. Node alerts are merged into notifications with information available at alert time only.
fleet60 / rack60: the first alert opens a notification; every alert of the fleet / rack within the next 60 minutes joins it."""
import sys, json; sys.path.insert(0, "/tmp/work/code")
from exp1_units import *
def merge(t, scope):  # returns notification id; t sorted within scope
    o = np.lexsort((t, scope)); nid = np.empty(len(t), int); c = -1; ps = None; op = -99
    tt, ss = t[o], scope[o]
    for i in range(len(o)):
        if ss[i] != ps or tt[i] - op >= SIL: c += 1; op = tt[i]; ps = ss[i]
        nid[o[i]] = c
    return nid
DAYS = len(np.unique((np.flatnonzero(test & scor.any(0)) + t0) // 96))
def notif(r, t, timely, bad):
    o = {}
    for nm, sc in (("node", None), ("slot", "slot"), ("fleet60", np.zeros(len(r), int)), ("rack60", nodes[r] // 20)):
        nid = np.arange(len(r)) if sc is None else (pd.factorize(t)[0] if isinstance(sc, str) else merge(t, sc))
        n = nid.max() + 1; hit = np.bincount(nid, weights=timely, minlength=n); fb = np.bincount(nid, weights=bad, minlength=n); m = np.bincount(nid, minlength=n)
        o[nm] = dict(n=int(n), true=int((hit > 0).sum()), maj=int((hit / m >= .5).sum()), false=int(((hit == 0) & (fb > 0)).sum()), per_day=n / DAYS, false_per_day=float(((hit == 0) & (fb > 0)).sum() / DAYS), median_size=float(np.median(m)), max_size=int(m.max()))
    return o
if __name__ == "__main__":
    print("calendar days with scorable slots", DAYS)
    R_ = {}
    for B in (1, 5, 10, 50):
        for s in "ABC":
            d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == B)].sort_values(["r", "t"])
            x = notif(d.r.values.astype(int), d.t.values.astype(int), (d.kind == "timely").values.astype(float), d.kind.isin(["late", "unmatched"]).values.astype(float))
            R_[f"{s}_{B}"] = x
            print(s, B, {k: (v["n"], v["true"], v["maj"], round(v["false_per_day"], 2), v["median_size"], v["max_size"]) for k, v in x.items()})
    json.dump(R_, open("/tmp/work/exp2.json", "w"))
