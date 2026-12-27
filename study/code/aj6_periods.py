"""First and last time in the records of every data set, for the column "Period" of the table of data sets.

Reads the raw records and the tables made from them (paths of this container) and writes results/checks/periods.csv with one row
per data set and kind of record: jobs (first start, last end), telemetry (first and last sample), failures (first and last end or
loss of a job that a node failure ended)."""
import glob
import json

import numpy as np
import pandas as pd

OUT = "/mnt/project-files/paper2/results/checks/periods.csv"
TABLES = "/dev/shm/tables"
rows = []


def add(system, kind, first, last, count):
    day = lambda x: pd.Timestamp(x).strftime("%Y-%m-%d")
    rows.append(dict(system=system, records=kind, first=day(first), last=day(last), count=int(count)))


def seconds(x, origin="1970-01-01"):
    return pd.Timestamp(origin) + pd.to_timedelta(float(x), unit="s")


# systems with tables: Mira counts from 1 January 2013, Intrepid from 1 January 2012
for system, origin in (("marconi100", "1970-01-01"), ("mira", "2013-01-01"), ("theta", "1970-01-01"), ("stampede", "1970-01-01"), ("intrepid", "2012-01-01")):
    loss = pd.read_parquet(f"{TABLES}/{system}_losses.parquet").S
    add(system, "failures", seconds(loss.min(), origin), seconds(loss.max(), origin), len(loss))
    if system in ("mira", "theta", "intrepid"):
        m = json.load(open(f"{TABLES}/{system}_meta.json"))
        add(system, "error log", seconds(m["t0"], origin), seconds(m["t1"], origin), 0)
    else:
        j = pd.read_parquet(f"{TABLES}/{system}_jobs.parquet", columns=["a", "e"])
        add(system, "jobs", seconds(j.a.min(), origin), seconds(j.e.max(), origin), len(j))

# SURF Lisa: job table and 30-second telemetry
j = pd.read_parquet("/tmp/lisa/jobs.parquet", columns=["start_date", "end_date", "state"])
c = pd.read_parquet("/tmp/lisa/coverage.parquet")
add("lisa", "jobs", j.start_date.min(), j.end_date.max(), len(j))
add("lisa", "telemetry", seconds(c["first"].min()), seconds(c["last"].max()), c.n.sum())
f = j[j.state == "NODE_FAIL"]
add("lisa", "failures", f.end_date.min(), f.end_date.max(), len(f))

# Seren: job table; the telemetry period is that of the losses which addendum A dates (printed by a3_seren_clock.py)
d = pd.read_csv("/tmp/acme/seren/trace_seren.csv", low_memory=False, usecols=["start_time", "end_time", "state"])
f = d[(d.state == "NODE_FAIL") & d.start_time.notna()]
time = lambda x: pd.to_datetime(x, utc=True, errors="coerce").dt.tz_localize(None)
add("seren", "jobs", time(d.start_time).min(), time(d.end_time).max(), len(d))
add("seren", "failures", time(f.end_time).min(), time(f.end_time).max(), len(f))

# MIT Supercloud, Adastra, CC-IN2P3, Eagle, Helios: job tables
d = pd.read_csv("/tmp/dl/sc/slurm-log.csv", low_memory=False, usecols=["state", "time_start", "time_end"])
d = d[(d.time_start > 0) & (d.time_end > 0)]
f = d[d.state == 7]
add("mit", "jobs", seconds(d.time_start.min()), seconds(d.time_end.max()), len(d))
add("mit", "failures", seconds(f.time_end.min()), seconds(f.time_end.max()), len(f))
d = pd.read_parquet("/tmp/dl/adastra/meta.parquet", columns=["start_time", "end_time", "job_state"])
f = d[d.job_state == "NODE_FAIL"]
add("adastra", "jobs", d.start_time.min(), d.end_time.max(), len(d))
add("adastra", "failures", f.end_time.min(), f.end_time.max(), len(f))
names = "jobid state account user partition submit eligible start end timelimit elapsed allocmem maxrss alloccpus totalcpu allocgpus started maxdiskwrite nsteps el9 hostnames".split()
d = pd.read_csv("/tmp/dl/in2p3/nf.tsv", sep="\t", header=None, names=names, na_values="NULL")
f = d[(d.started == 1) & d.start.notna() & d.end.notna()]
add("ccin2p3", "failures", seconds(f.end.min()), seconds(f.end.max()), len(f))
d = pd.read_parquet("/tmp/work/e5_eagle.parquet")
for month, g in d.groupby("month"):
    add("eagle " + month, "failures", seconds(g.S.min()), seconds(g.S.max()), len(g))
d = pd.read_csv("/mnt/project-files/paper2/results/ceiling/helios_jobs.csv")
add("helios", "failures", d.e.min(), d.e.max(), len(d))

# Philly: minutes with a reading of any machine
z = np.load("/tmp/ext/philly_cpu.npz")
k = np.flatnonzero(np.isfinite(z["A"]).any(1))
add("philly", "telemetry", seconds((int(z["t0"]) + k[0]) * 60), seconds((int(z["t0"]) + k[-1]) * 60), len(k))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out.to_string(index=False))
