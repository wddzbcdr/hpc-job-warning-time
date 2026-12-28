"""One real failure for the figure of the three clocks, chosen by a rule and not by eye: of all interrupted jobs in the test
blocks of Marconi100 whose loss is dated by a heartbeat, that had run for two hours or more, whose failing node has power
readings in the hour before the loss and scores on all sides, the one whose two delays (recorded end, label) are closest to
the medians of all incidents.
usage: ar1_typical_failure.py RESULTS_DIR     (reads the intermediate files in /tmp/work; writes clock/typical_failure*.csv)"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES, D = Path(sys.argv[1]), "/tmp/work/"
med = pd.read_csv(RES / "clock/r3_all_systems.csv").set_index("record")["median"]
E_, L_ = med["Marconi100, end of job"], med["Marconi100, monitoring label"]
b = pd.read_parquet(D + "s3_base.parquet").set_index("i")
G = [pd.read_parquet(f"{D}b13_seed{s}.parquet") for s in (0, 1, 2)]                    # scores as percentiles of all scores in the block
P = pd.concat([pd.read_parquet(f).query("kind == 'job'") for f in sorted(glob.glob(D + "p1_2*.parquet"))])
rows = []
for u, g in G[0].groupby("u"):
    j, p = b.loc[u], P[P.uid == u]
    if j.S != j.S or not len(p):
        continue
    node = p.node.iloc[0]
    g, d = g[g.n == node], (p.t - j.S) / 60
    if (j.S - j.a) < 7200 or ((d > -60) & (d < 0)).sum() < 100 or ((g.d > -180) & (g.d <= 0)).sum() < 8 or (g.d > 0).sum() < 2:
        continue
    E, L = (j.e - j.S) / 60, j.labl + (j.e - j.S) / 60
    rows.append(dict(record=u, node=node, loss=j.S, end_minutes=E, label_minutes=L, run_hours=(j.S - j.a) / 3600, nodes=int(j.n), distance=abs(E - E_) + abs(L - L_)))
R = pd.DataFrame(rows).sort_values("distance").reset_index(drop=True)
x = R.iloc[0]
print(len(R), "failures to choose from; the next two:", R.distance[1:3].round(2).tolist())
print(x.to_string(), pd.to_datetime(x.loss, unit="s"))
R.head(1).drop(columns="distance").assign(candidates=len(R)).to_csv(RES / "clock/typical_failure.csv", index=False)
p = P[P.uid == x.record].assign(minutes=lambda q: ((q.t - x.loss) / 60).round(3)).sort_values("minutes")
p[["minutes", "p"]].rename(columns={"p": "watt"}).to_csv(RES / "clock/typical_failure_power.csv", index=False)
s = pd.concat([q[(q.u == x.record) & (q.n == x.node)].set_index("d")[["A", "B", "C"]] for q in G]).groupby(level=0).agg(["mean", "min", "max"])
s.columns = [f"{ {'A': 'history', 'B': 'sensors', 'C': 'both'}[a]}_{k}" for a, k in s.columns]
s.index.name = "minutes"
s[s.index > -200].round(4).to_csv(RES / "clock/typical_failure_scores.csv")
print(s[s.index > -100].round(3).to_string())
