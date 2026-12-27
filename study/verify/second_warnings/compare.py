"""Compares the second lists of warnings and events with the stored ones and writes one row per system.

usage: compare.py WORK [TABLES [OUT.csv]]

The stored tables of Mira number the node boards in the order of their first appearance. The program finds the number of each
board from the warnings whose rule and time occur once in both lists, and checks that one number always means one board."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import renumber

WORK = sys.argv[1]
TABLES = sys.argv[2] if len(sys.argv) > 2 else "../../data/tables"
PERIOD = {"mira": ("2013-01-01", "2013-04-09", "2020-03-09"), "intrepid": ("2012-01-01", "2012-11-01", "2014-01-01")}   # origin of the clock, first day, day after the last


def candidates(b, t0, t1):
    """rules with at least one warning and at most five notifications a day in the first 60% of the period"""
    cut, keep = t0 + 0.6 * (t1 - t0), set()
    for rule, t in b[(b.t >= t0) & (b.t < cut)].groupby("rule").t:
        t, n, i = np.sort(t.values), 0, 0
        while i < len(t):                                                      # a notification holds all warnings of the next 60 minutes
            n, i = n + 1, np.searchsorted(t, t[i] + 3600)
        if n <= 5 * (cut - t0) / 86400:
            keep.add(rule)
    return keep


rows = []
for system in ("mira", "theta", "intrepid"):
    if not os.path.exists(f"{WORK}/second_{system}_warnings.parquet"):
        continue
    if system == "theta":                                                      # from the first message to the last
        t0, t1 = pd.read_csv(f"{WORK}/second_theta_period.csv").iloc[0]
    else:
        origin, first, last = map(pd.Timestamp, PERIOD[system])
        t0, t1 = (first - origin).total_seconds(), (last - origin).total_seconds()
    a, b = pd.read_parquet(f"{TABLES}/{system}_alerts.parquet"), pd.read_parquet(f"{WORK}/second_{system}_warnings.parquet")
    e, f = pd.read_parquet(f"{TABLES}/{system}_events.parquet"), pd.read_parquet(f"{WORK}/second_{system}_events.parquet")
    for d in (a, b, e, f):
        d["ms"] = np.round(d.t.astype(float) * 1000).astype("int64")
    a["rule"], b["rule"] = a.rule.astype(str), b.rule.astype(str)
    b = b[(b.t >= t0) & (b.t < t1)]
    mine = candidates(b, t0, t1)
    print(system, "candidates stored", a.rule.nunique(), "second", len(mine), "only stored", sorted(set(a.rule) - mine)[:5], "only second", sorted(mine - set(a.rule))[:5])
    b = b[b.rule.isin(set(a.rule))]
    f = f[(f.t >= t0) & (f.t < t1)]
    if system == "mira":
        name = renumber(a, b)
        unknown = sorted((set(a.unit) | set(e.unit)) - set(name.index))
        a["unit"], e["unit"] = a.unit.map(name).fillna(-9).astype(int), e.unit.map(name).fillna(-9).astype(int)
        print("mira: boards identified", len(name), "not identified", len(unknown))
    for what, x, y, on in (("warnings", a, b, ["rule", "unit", "ms"]), ("events", e, f, ["unit", "ms"])):
        assert not x.duplicated(on).any() and not y.duplicated(on).any()
        m = x[on].merge(y[on], on=on, how="outer", indicator=True)
        n = m._merge.value_counts()
        rows.append({"system": system, "list": what, "rules": a.rule.nunique() if what == "warnings" else "", "stored": len(x), "second": len(y),
                     "both": int(n["both"]), "only stored": int(n["left_only"]), "only second": int(n["right_only"])})
        if n["both"] < len(m):
            print(system, what, "\n", m[m._merge != "both"].head(10).to_string())
rows = pd.DataFrame(rows)
print(rows.to_string(index=False))
if len(sys.argv) > 3:
    rows.to_csv(sys.argv[3], index=False)
