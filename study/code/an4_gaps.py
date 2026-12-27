"""Days without any record in the error log, the telemetry and the job table of the five main systems.

A day without a record in the log of errors is not proof of a gap, but several such days in a row in a log that has thousands of entries
per day are. The list shows every run of two or more days without a record between the first and the last day of a source.
usage: an4_gaps.py TABLES OUT.csv      (reads /tmp/alcf/red and /tmp/work/fresco, the reduced raw records of this container)"""
import glob
import sys

import numpy as np
import pandas as pd

TABLES, OUT = sys.argv[1:3]
RAW, DAY = "/tmp/alcf/red/", 86400
sources = {}


def days(seconds, origin="1970-01-01"):
    """numbers of the days, counted from 1970, on which something was recorded, with the number of records"""
    s = np.asarray(seconds, float)
    s = s[np.isfinite(s)] + pd.Timestamp(origin).timestamp()
    return pd.Series(1, index=np.floor(s / DAY).astype(int)).groupby(level=0).sum()


def running(a, e, origin="1970-01-01"):
    """days on which at least one job ran"""
    a, e = (np.asarray(x, float) + pd.Timestamp(origin).timestamp() for x in (a, e))
    first, last = np.floor(a / DAY).astype(int), np.floor(e / DAY).astype(int)
    base, n = first.min(), last.max() - first.min() + 2
    d = np.zeros(n)
    np.add.at(d, first - base, 1)
    np.add.at(d, last - base + 1, -1)
    c = np.cumsum(d)[:-1]
    return pd.Series(c, index=np.arange(base, base + n - 1))[lambda x: x > 0]


mira = pd.concat([pd.read_parquet(f, columns=["t"]).t.dt.floor("D").value_counts() for f in sorted(glob.glob(RAW + "ANL-ALCF-RE-MIRA_*[0-9].parquet"))]).groupby(level=0).sum()
mira.index = (mira.index - pd.Timestamp("1970-01-01")).days
sources["mira", "event log"] = mira
t = pd.to_datetime(pd.read_parquet(RAW + "intrepid_ras.parquet", columns=["EVENT_TIME"]).EVENT_TIME.str.strip(), errors="coerce", format="mixed")
sources["intrepid", "event log (errors and fatal events)"] = days((t - pd.Timestamp("1970-01-01")).dt.total_seconds())
sources["theta", "hardware error log"] = days(pd.read_parquet(RAW + "theta_node.parquet", columns=["t"]).t)
slots = pd.concat([pd.read_parquet(f, columns=["slot"]).slot.value_counts() for f in sorted(glob.glob("/tmp/work/fresco/S_*_slots.parquet"))])
sources["stampede", "samples of the nodes"] = slots.groupby(np.floor(slots.index * 600 / DAY).astype(int)).sum()
for system, origin in (("marconi100", "1970-01-01"), ("mira", "2013-01-01"), ("theta", "1970-01-01"), ("intrepid", "2012-01-01"), ("stampede", "1970-01-01")):
    j = pd.read_parquet(f"{TABLES}/{system}_jobs.parquet", columns=["a", "e"]).dropna()
    sources[system, "job table"] = running(j.a[j.e >= j.a], j.e[j.e >= j.a], origin)

rows = []
for (system, source), c in sources.items():
    c = c.sort_index()
    have = c.index.to_numpy()
    rows.append(dict(system=system, source=source, first=str(pd.Timestamp(have[0], unit="D").date()), last=str(pd.Timestamp(have[-1], unit="D").date()),
                     days=int(have[-1] - have[0] + 1), days_with_records=len(have), gap_from="", gap_to="", gap_days=0))
    step = np.diff(have)
    for i in np.flatnonzero(step > 2):
        rows.append(dict(system=system, source=source, gap_from=str(pd.Timestamp(have[i] + 1, unit="D").date()), gap_to=str(pd.Timestamp(have[i + 1] - 1, unit="D").date()), gap_days=int(step[i] - 1)))
d = pd.DataFrame(rows)
d.to_csv(OUT, index=False)
print(d.to_string())
