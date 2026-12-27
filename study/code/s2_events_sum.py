"""All node events of the replay: node lost before the label, or alive when the label turned? And: were the alerts that 'catch' an event issued before or after the node was lost?"""
import glob, json, sys, os; sys.path.insert(0, "/tmp/work/code")
from common import *
X = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/tmp/work/s2_life_*.parquet"))]); Q = P.merge(X[["node", "k", "hb", "sil", "back", "boot", "phb", "psil"]], on=["node", "k"], how="left"); Q["hb"] = Q.hb.fillna(False).astype(bool)
c = np.select([~Q.hb, Q.sil.isna(), Q.sil >= -60, Q.sil >= -1440], ["no heartbeat data", "alive when the label turned", "lost 0-60 min before the label", "silent for 1-24 h before"], "silent for more than a day before"); Q["cls"] = c; Q["d"] = Q.k // 96
t = Q.groupby("cls").agg(events=("k", "size"), slots=("k", "nunique"), days=("d", "nunique"), shared=("shared", "mean")); t["share"] = t.events / len(Q); print(len(Q), "events"); print(t.round(3).to_string()); print("placebo one day earlier, gap of <=60 min so far:", round(((Q.psil >= -60)[Q.phb.fillna(False).astype(bool)]).mean(), 4))
lost = Q[Q.cls.str.startswith("lost")]; q = lambda x: np.nanquantile(x, [.1, .25, .5, .75, .9]).round(1).tolist(); print("lost nodes: last sign of life -> label, events", q(-lost.sil), "| per onset slot", len(lost.groupby("k")), q(-lost.groupby("k").sil.median())); Q.to_parquet("/tmp/work/s2_events.parquet")
E = X.set_index(["node", "k"]).sil.to_dict(); H = X.set_index(["node", "k"]).hb.to_dict()
for win in ("main", "short", "long"):
    A = pd.read_parquet(R + f"alerts_{win}.parquet"); lo, hi = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}[win]
    for s in "ABC":
        for B in (5, 50):
            d = A[(A.set == s) & (A.bud == B) & (A.kind == "timely")]; n = len(d); u = d.drop_duplicates(["node", "ev"]); si = np.array([E.get((a, k), np.nan) for a, k in zip(u.node, u.ev)]); lead = (u.ev.values - u.t.values - 1) * 15; dead = np.isfinite(si) & (-si > lead) & (si > -1440); alive_left = np.where(np.isfinite(si), lead + si, np.nan)
            print(win, s, B, "events caught", len(u), "| lead to the label q10/50/90", np.quantile(lead, [.1, .5, .9]).tolist() if len(u) else None, "| node already silent at the alert", int(dead.sum()), "| node lost later, minutes left median", round(float(np.nanmedian(alive_left[alive_left > 0])), 1) if (alive_left > 0).any() else None, int((alive_left > 0).sum()), "| node never lost (alive at the label)", int(np.isnan(si).sum()))
