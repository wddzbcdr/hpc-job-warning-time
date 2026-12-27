"""Addendum AC: the row of Mira in results/ceiling/more_systems.csv, computed as for Eagle and Stampede (e6_more_systems.py), from the lost jobs in data/tables.

usage: ak4_mira_opportunity.py TABLES more_systems.csv [dry]"""
import sys

import pandas as pd

sys.path.insert(0, "/mnt/project-files/paper2/toolkit")
import jobclock as jc

TABLES, OUT = sys.argv[1:3]
d = pd.read_parquet(TABLES + "/mira_losses.parquet").sort_values("S").drop_duplicates("job")
d["inc"] = jc.incidents(d.S.values, 30)
c = jc.ceiling(d, leads=(15,)).iloc[0]
row = {"name": "Mira", "v": round(c.incidents, 3), "incidents": d.inc.nunique(), "inc>=15_ci": f"{c.lo:.3f} {c.hi:.3f}"}
print(row, len(d), "jobs")
if len(sys.argv) < 4:
    m = pd.read_csv(OUT)
    m = m.astype({"incidents": "int64"})
    for k, v in row.items():
        m.loc[m.name == "Mira", k] = v
    m.to_csv(OUT, index=False)
    print(m.to_string(index=False))
