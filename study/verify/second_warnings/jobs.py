"""Does a stored warning belong to the job that ran on its unit? The raw records say so themselves: an event of Mira and Intrepid names the
partition on which it happened, and a hardware error of Theta names the job. The program compares both with the job that the stored
tables give to every warning.

usage: jobs.py mira|intrepid RAW WORK [TABLES [OUT.csv]]     needs the lists made by bluegene.py in WORK
       jobs.py theta RAW FOLDED [TABLES [OUT.csv]]           FOLDED: monthly files of code/t1_reduce.py, which copies the job number of the record

RAW holds the public job tables (ANL-ALCF-DJC-*.csv.gz). Counts of warnings:
same       the record names the partition (or the job) of the stored job
part       it names a place inside the partition of the stored job: a part of the partition or, on Intrepid, a diagnostic run on one of its midplanes
no place   it names a diagnostic run or a handler of Mira, whose names (_DIAGS_R0A-M1, DefaultControlEventListener) cannot be compared with coordinates
other      it names a partition elsewhere, or another job
missed     the table has no job, but a job runs on that partition at this time (Theta: the record names a job)
idle       the table has no job, and none runs on the partition that the record names
silent     the record names nothing; `silent, job` of them have a job in the table
no size    the job has no node count in the public table, so our table of jobs leaves it out"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common

SYSTEM, RAW, WORK = sys.argv[1:4]
TABLES = sys.argv[4] if len(sys.argv) > 4 else "../../data/tables"
ORIGIN = pd.Timestamp({"mira": "2013-01-01", "intrepid": "2012-01-01", "theta": "1970-01-01"}[SYSTEM])

raw = pd.concat([pd.read_csv(f, usecols=["COBALT_JOBID", "START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED", "LOCATION"], dtype=str)
                 for f in sorted(glob.glob(f"{RAW}/ANL-ALCF-DJC-{SYSTEM.upper()}_*.csv.gz"))], ignore_index=True)
for k, c in (("a", "START_TIMESTAMP"), ("e", "END_TIMESTAMP")):
    raw[k] = (pd.to_datetime(raw[c], format="ISO8601") - ORIGIN).dt.total_seconds()
raw["nodes"] = raw.NODES_USED.astype(float)
raw["name"] = raw.LOCATION.str.strip() if SYSTEM != "theta" else raw.COBALT_JOBID.str.strip()
raw = raw.dropna(subset=["a", "e", "name"]).drop_duplicates("COBALT_JOBID")

warnings = pd.read_parquet(f"{TABLES}/{SYSTEM}_alerts.parquet")
warnings["ms"] = np.round(warnings.t.astype(float) * 1000).astype("int64")
warnings["rule"] = warnings.rule.astype(str)
if SYSTEM == "mira":
    second = pd.read_parquet(f"{WORK}/second_mira_warnings.parquet").assign(ms=lambda d: np.round(d.t * 1000).astype("int64")).astype({"rule": str})
    warnings["unit"] = warnings.unit.map(common.renumber(warnings, second)).fillna(-1).astype(int)
warnings["message"] = warnings.rule.str.replace(r" c=\d+$", "", regex=True)
w = warnings.drop_duplicates(["message", "unit", "ms"])[["message", "unit", "ms", "t", "job"]]

# what the record at the time of the warning names
if SYSTEM == "theta":
    place = re.compile(r"c(\d+)-(\d+)c(\d)s(\d+)(?:a\d+)?n(\d)$")
    kinds, found = set(w.message), []
    for f in sorted(x for x in glob.glob(f"{WORK}/2*.parquet") if not x.endswith("_msg.parquet")):
        d = pq.read_table(f, columns=["COMPONENT_NAME", "COMPONENT_TYPE_STRING", "ERROR_CATEGORY_STRING", "ERROR_CODE", "t", "COBALT_JOBID"],
                          filters=[("COMPONENT_TYPE_STRING", "in", ["rt_node", "rt_aries_nic"]), ("ERROR_CATEGORY_STRING", "!=", "GHAL_ARIES_INFORMATIONAL")]).to_pandas()
        d["message"] = np.where(d.COMPONENT_TYPE_STRING == "rt_aries_nic", "NIC ", "") + d.ERROR_CATEGORY_STRING.str.replace("GHAL_ARIES_", "").str.replace("_ERRORS", "").str.replace("_ERROR", "") + " " + d.ERROR_CODE
        d = d[d.message.isin(kinds)]
        number = {n: (lambda m: ((int(m[2]) * 12 + int(m[1])) * 3 + int(m[3])) * 64 + int(m[4]) * 4 + int(m[5]) if m else -1)(place.match(n)) for n in d.COMPONENT_NAME.unique()}
        d = pd.DataFrame({"message": d.message.astype(str), "unit": d.COMPONENT_NAME.map(number).astype("int64"), "ms": d.t.astype("int64") * 1000, "name": d.COBALT_JOBID})
        found.append(d.merge(w[["message", "unit", "ms"]].astype({"unit": "int64"}), on=["message", "unit", "ms"]))
    found = pd.concat(found, ignore_index=True)
else:
    found = []
    for f in sorted(glob.glob(f"{WORK}/{SYSTEM}_2*.parquet")):
        d = pq.read_table(f, filters=[("unit", ">=", 0), ("fatal", "==", False)])
        d = pa.table({"message": d["message"], "unit": d["unit"], "t": d["t"], "name": d["partition"]}).to_pandas()
        d["ms"] = np.round(d.t * 1000).astype("int64")
        found.append(d.merge(w[["message", "unit", "ms"]].astype({"unit": d.unit.dtype}), on=["message", "unit", "ms"]).drop(columns="t"))
    found = pd.concat(found, ignore_index=True)
found["name"] = found.name.astype(object).where(found.name.notna(), "").astype(str).str.strip()
names = found.groupby(["message", "unit", "ms"], observed=True).name.agg(lambda x: tuple(sorted(set(x) - {""}))).rename("names").reset_index()
w = w.merge(names, on=["message", "unit", "ms"], how="left")
print(SYSTEM, "warnings (message, unit, time)", len(w), "without a record", int(w.names.isna().sum()))
w["names"] = w.names.map(lambda x: x if isinstance(x, tuple) else ())

# names of the job that the tables give: all jobs with this start, end and size
jobs = pd.read_parquet(f"{TABLES}/{SYSTEM}_jobs.parquet").set_index("job")[["a", "e", "nodes"]]
key = lambda d: list(zip(np.round(d.a).astype("int64"), np.round(d.e).astype("int64"), d.nodes.astype("int64")))
by_key = raw.assign(key=key(raw)).groupby("key").name.agg(set)
given = jobs.loc[np.intersect1d(w.job[w.job >= 0], jobs.index)]
given = dict(zip(given.index, by_key.reindex(key(given))))
print("jobs with a warning", len(given), "not in the raw table", sum(not isinstance(v, set) for v in given.values()))
running = {n: (g.a.values, g.e.values) for n, g in raw.groupby("name")}


def busy(name, t):
    a, e = running.get(name, (np.zeros(0), np.zeros(0)))
    return bool(((a <= t) & (t < e)).any())


def corners(name):
    """first and last midplane of a partition of Mira in the network, None for other names"""
    m = re.match(r"^MIR-([0-9A-F]{4})[0-9A-F]-([0-9A-F]{4})[0-9A-F]-", name)
    return tuple([int(c, 16) // 4 for c in g] for g in m.groups()) if m else None


def midplanes(name):
    """midplanes of a partition or a diagnostic run of Intrepid; its names give racks (row, column) and midplanes"""
    m = re.search(r"R(\d)(\d)-R(\d)(\d)", name)
    if m:
        a, b, c, d = map(int, m.groups())
        return {(r, k, x) for r in range(a, c + 1) for k in range(b, d + 1) for x in (0, 1)}
    m = re.search(r"R(\d)(\d)(?:-M(\d))?", name)
    return {(int(m[1]), int(m[2]), x) for x in ((int(m[3]),) if m[3] else (0, 1))} if m else set()


def inside(part, whole):
    """does the partition whole hold the place part? On Mira the first and the last coordinate decide in every direction, also across the edge"""
    if SYSTEM == "intrepid":
        return bool(midplanes(part)) and midplanes(part) <= midplanes(whole)
    p, w = corners(part), corners(whole)
    if not p or not w:
        return False
    for a, b, c, d, n in zip(p[0], p[1], w[0], w[1], (2, 3, 4, 4)):
        if (b - a) % n + (a - c) % n > (d - c) % n:
            return False
    return True


def judge(job, t, names):
    if not names:
        return "silent, job" if job >= 0 else "silent"
    if job >= 0 and job not in given:
        return "no size"
    if job >= 0:
        own = given[job] if isinstance(given[job], set) else set()
        if own & set(names):
            return "same"
        if any(inside(n, o) for n in names for o in own):
            return "part"
        return "no place" if SYSTEM == "mira" and not any(corners(n) for n in names) else "other"
    return "missed" if any(busy(n, t) for n in names) else "idle"


w["result"] = [judge(j, t, n) for j, t, n in zip(w.job, w.t, w.names)]
r = w.result.value_counts().reindex(["same", "part", "no place", "other", "missed", "idle", "silent, job", "silent", "no size"], fill_value=0)
print(r.to_string())
print(w[w.result.isin(["other", "missed"])].head(12).assign(given=lambda d: d.job.map(given).astype(str)).drop(columns="ms").to_string())
if len(sys.argv) > 5:
    r.rename_axis("result").rename("warnings").reset_index().assign(system=SYSTEM)[["system", "result", "warnings"]].to_csv(sys.argv[5], index=False)
