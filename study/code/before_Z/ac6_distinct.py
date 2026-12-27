"""Addendum Y8: how many different later incidents do the deployments of a standard warn in time, over all budgets and seeds?
Budgets are nested and seeds share the data, so the sums over deployments count some incidents several times.
usage: ac6_distinct.py TABLES FINAL_DIR OUT.csv"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/project-files/paper2/toolkit")
import jobclock as jc

tables, final, out = sys.argv[1:4]
W = jc.Window()
read = lambda n: pd.read_parquet(f"{tables}/{n}.parquet")


def warned(alerts, on_jobs, losses, units):
    d = losses[losses.a.notna()].sort_values("S", kind="stable").drop_duplicates(["inc", "job"])
    hit, _ = jc.caught(alerts, d, units, W, alert_jobs=on_jobs)
    return set(d.inc.values[hit])


rows = []
L = read("marconi100_busy_losses")
L["inc"] = jc.incidents(L.S.values, W.incident_gap)
L = L[L.m > 0]
N = int(round(read("marconi100_blocks").units.mean()))
for s in (0, 1, 2):
    c = pd.read_csv(f"{final}/m100_choice_seed{s}_partner_lost_node.csv")
    A, at = read(f"marconi100_alerts_seed{s}"), read(f"marconi100_alert_jobs_seed{s}")
    for r in c[c.pick != "none"].itertuples():
        g = A[(A["set"] == r.pick) & (A.budget == r.budget) & (A.fold == r.fold) & (A.part == "t")]
        j = at.merge(g[["unit", "t"]].drop_duplicates(), on=["unit", "t"])[["t", "job", "nodes"]]
        x = warned(g, j, L[L.block == r.fold], N)
        assert len(x) == r.later, (s, r.fold, r.budget, len(x), r.later)
        rows.append(dict(system="m100", standard=r.standard, seed=s, budget=r.budget, block=r.fold, incidents=" ".join(map(str, sorted(x)))))
m = json.load(open(f"{tables}/stampede_meta.json"))
L, A = read("stampede_losses"), read("stampede_alerts")
L["inc"] = jc.incidents(L.S.values, W.incident_gap)
L = L[(L.S >= m["cut"]) & (L.S < m["t1"])]
c = pd.read_csv(f"{final}/stampede_choice.csv")
for r in c[c.pick != "none"].itertuples():
    g = A[(A.part == "later") & (A.seed == r.seed) & (A.budget == r.budget) & (A.model == r.pick)]
    x = warned(g, g[["t", "job", "nodes"]], L, m["n_units_later"])
    assert len(x) == r.later, (r.seed, r.budget, len(x), r.later)
    rows.append(dict(system="stampede", standard=r.standard, seed=r.seed, budget=r.budget, block=0, incidents=" ".join(map(str, sorted(x)))))
R = pd.DataFrame(rows)
R.to_csv(out, index=False)
n = lambda x: len({i for y in x for i in y.split()})
g = R.groupby(["system", "standard"], sort=False)
print(pd.DataFrame(dict(deployments=g.size(), summed=g.incidents.agg(lambda x: sum(len(y.split()) for y in x)), different=g.incidents.agg(n))).to_string())
print(R.groupby(["system", "standard", "seed"], sort=False).incidents.agg(n).to_string())
