"""Addendum AC: every value that occurs in the text fields on which the programs filter, for all systems.

On Mira the severity 'FATAL' was written with blanks behind it for 59 days, and the filter missed it. This script lists the values as the
raw records hold them (or as the first step kept them, before any filter), marks those with blanks at an end or with other capitals, and
counts the times that could not be read. Mira itself is covered by verify/second_warnings/mira_log_format.py.

usage: ak3_field_values.py OUT.csv   (reads the raw files and first-step files of this container)"""
import bz2
import collections
import glob
import io
import json
import subprocess
import sys
import zipfile

import pandas as pd
import pyarrow.parquet as pq

rows = []


def add(system, source, field, counts):
    """counts: value -> number of records"""
    known = {str(v).strip().upper() for v in counts}
    for v, n in sorted(counts.items(), key=lambda x: -x[1]):
        s = str(v)
        twin = sum(1 for w in counts if str(w).strip().upper() == s.strip().upper()) > 1
        rows.append(dict(system=system, source=source, field=field, value=repr(s), records=int(n), blanks_at_an_end=s != s.strip(), second_spelling=twin))
    print(system, field, len(counts), "values,", sum(counts.values()), "records,", len(known), "different ones", flush=True)


def tally(series):
    return series.astype(object).where(series.notna(), "(empty)").value_counts().to_dict()


# Intrepid: the event log as it was read, without stripping
r = pd.read_parquet("/tmp/alcf/red/intrepid_ras.parquet", columns=["SEVERITY", "CATEGORY", "CTLACTION", "EVENT_TIME"])
for c in ("SEVERITY", "CATEGORY", "CTLACTION"):
    add("intrepid", "event log", c, tally(r[c]))
bad = pd.to_datetime(r.EVENT_TIME.str.strip(), format="ISO8601", errors="coerce").isna().sum()
add("intrepid", "event log", "EVENT_TIME", {"read": len(r) - bad, "not read": bad})

# Theta: the first step keeps all records of the error log, folded to one row per component, message and minute
total = {c: collections.Counter() for c in ("COMPONENT_TYPE_STRING", "ERROR_CATEGORY_STRING", "EVENT_TIMESTAMP")}
files = [f for f in sorted(glob.glob("/tmp/alcf/tred/2*.parquet")) if not f.endswith("_msg.parquet")]
assert len(files) == 80
for f in files:
    d = pq.read_table(f, columns=["COMPONENT_TYPE_STRING", "ERROR_CATEGORY_STRING", "t", "n"]).to_pandas()
    for c in ("COMPONENT_TYPE_STRING", "ERROR_CATEGORY_STRING"):
        total[c].update(d.groupby(c, observed=True).n.sum().to_dict())
    total["EVENT_TIMESTAMP"].update({"read": int(d.n[d.t >= 0].sum()), "not read": int(d.n[d.t < 0].sum())})
for c in total:
    add("theta", "hardware error log", c, total[c])

# Stampede and Marconi100: status of every job
n = collections.Counter()
for f in sorted(glob.glob("/tmp/work/fresco/S_*_jobs.parquet")):
    n.update(tally(pd.read_parquet(f, columns=["st"]).st))
add("stampede", "job table, 62 months", "exitcode", n)
n = collections.Counter()
for f in sorted(glob.glob("/tmp/work/jobs_*.parquet")):
    n.update(tally(pd.read_parquet(f, columns=["state"]).state))
add("marconi100", "job table, one row per job and node", "state", n)

# systems that serve only for the time that jobs had run or for the clocks
add("seren", "job table", "state", tally(pd.read_csv("/tmp/acme/seren/trace_seren.csv", low_memory=False, usecols=["state"]).state))
add("lisa", "job table", "state", sum((collections.Counter(tally(pd.read_parquet(f, columns=["state"]).state)) for f in glob.glob("/tmp/dl/lisa/s/part-*")), collections.Counter()))
add("adastra", "job table", "job_state", tally(pd.read_parquet("/tmp/dl/adastra/meta.parquet", columns=["job_state"]).job_state))
add("mit", "job table", "state (Slurm number, 7 = node failure)", tally(pd.read_csv("/tmp/dl/sc/slurm-log.csv", low_memory=False, usecols=["state"]).state))
z = zipfile.ZipFile("/tmp/helios/data.zip")
n = collections.Counter()
for f in z.namelist():
    if f.endswith("cluster_log.csv") and "__MACOSX" not in f:
        n.update(tally(pd.read_csv(io.BytesIO(z.read(f)), usecols=["state"]).state))
add("helios", "job table, four clusters", "state", n)

n = collections.Counter()
for f in sorted(glob.glob("/tmp/ext/eagle/*.bz2")):
    n.update(json.loads(line)["state"] for line in bz2.open(f, "rt"))
add("eagle", "job tables, three months", "state", n)
n = collections.Counter(str(j["status"]) for j in json.load(open(glob.glob("/tmp/ext/philly/**/cluster_job_log", recursive=True)[0])))
add("philly", "job log", "status", n)

# CC-IN2P3: the public files are read as a stream (1 GB) and not stored
n = collections.Counter()
for m in range(1, 13):
    url = f"https://zenodo.org/api/records/18668107/files/{m:02d}.tsv.tar.gz/content"
    p = subprocess.run(f"curl -sSL --retry 5 '{url}' | tar -xzO | cut -f2 | LC_ALL=C sort -S 200M | uniq -c", shell=True, capture_output=True, text=True, check=True)
    for line in p.stdout.splitlines():
        count, _, value = line.lstrip().partition(" ")
        n[value] += int(count)
add("ccin2p3", "job tables, twelve months", "state", n)

d = pd.DataFrame(rows)
d.to_csv(sys.argv[1], index=False)
print("values with blanks at an end or a second spelling:")
print(d[d.blanks_at_an_end | d.second_spelling].to_string(index=False))
