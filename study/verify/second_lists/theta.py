"""Lost jobs of Theta from the public hardware error logs and job tables of the Argonne Leadership Computing Facility.

usage: theta.py extract RAW WORK [PART OF]   reads the monthly logs (about 30 GB compressed) and keeps the fatal machine checks
       theta.py list RAW WORK                makes the list of lost jobs     RAW: folder with ANL-ALCF-{HARDWAREERROR,DJC}-THETA_*.csv.gz

A machine check is fatal if the processor marks it as uncorrected (UC) with corrupt context (PCC). The two marks are read from
the text of the record and, independently, from bits 61 and 57 of the status register that the record also contains.
The number of a node follows from its place in the machine: ((row * 12 + column) * 3 + chassis) * 64 + slot * 4 + node."""
import csv
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

import common

STEP, RAW, WORK = sys.argv[1:4]
CODE, LOG_TIME, TIME, COMPONENT, TEXT, REGISTERS, JOB = 0, 7, 10, 14, 17, 18, 19                   # columns of the log


def extract(files):
    for f in files:
        out = f"{WORK}/theta_fatal_{os.path.basename(f)[-24:-7]}.csv"
        if os.path.exists(out):
            continue
        # fixed strings first, because the logs hold billions of lines; both marks are looked for in either order
        p = subprocess.Popen(f"zcat '{f}' | LC_ALL=C grep -aF '\"MCE_ERROR\"' | LC_ALL=C grep -aF '\"\"PCC\"\": 1' | LC_ALL=C grep -aF '\"\"UC\"\": 1'",
                             shell=True, stdout=subprocess.PIPE, text=True, errors="replace")
        keep, n, unreadable = [], 0, 0
        for r in csv.reader(p.stdout):
            n += 1
            if len(r) != 20:
                unreadable += 1
                continue
            status = int(json.loads(r[REGISTERS])[2])
            keep.append([r[CODE], r[TIME], r[LOG_TIME], r[COMPONENT], r[JOB], int('"UC": 1' in r[TEXT] and '"PCC": 1' in r[TEXT]),
                         int(status >> 61 & 1 and status >> 57 & 1)])
        assert p.wait() in (0, 1)
        with open(out + ".part", "w", newline="") as h:
            csv.writer(h).writerows(keep)
        os.replace(out + ".part", out)
        print(os.path.basename(f), "lines with both marks", n, "unreadable", unreadable, flush=True)


def number(place):
    m = re.fullmatch(r"c(\d+)-(\d+)c(\d+)s(\d+)n(\d+)", place)
    column, row, chassis, slot, node = map(int, m.groups())
    return ((row * 12 + column) * 3 + chassis) * 64 + slot * 4 + node


def ranges(text, cut):
    parts = text.split(",")
    for p in parts[:-1] if cut else parts:                                # the last entry of a cut list can itself be cut
        a = p.split("-")
        yield int(a[0]), int(a[-1])


def make_list():
    d = pd.concat([pd.read_csv(f, header=None, dtype={4: str}, names=["code", "time", "log_time", "place", "log_job", "marks", "bits"])
                   for f in sorted(glob.glob(f"{WORK}/theta_fatal_*.csv"))], ignore_index=True)
    assert (d.marks == 1).all() and (d.bits == 1).all()
    d["node"] = d.place.map(number)
    d = d.sort_values(["node", "time"], kind="stable")
    lost = d[~(d.groupby("node").time.diff() < 3600)].sort_values("time", kind="stable")
    seconds = lambda c: c.astype("datetime64[s]").astype("int64")
    j = common.jobs(RAW, "THETA").sort_values("start", kind="stable").reset_index(drop=True)
    a, e, place, cut = seconds(j.start).values, seconds(j.end).values, j.LOCATION.values, (j.LOCATION.str.len() >= 2047).values
    found = []
    for x in lost.itertuples():
        near = np.flatnonzero((a < x.time) & (e >= x.time - 600))
        hit = [i for i in near if any(lo <= x.node <= hi for lo, hi in ranges(place[i], cut[i]))]
        if not hit and isinstance(x.log_job, str):                         # the log names the job, and the list of that job is cut
            hit = [i for i in near if cut[i] and str(j.job_id[i]) == x.log_job]
        found.append(max(hit, key=lambda i: a[i]) if hit else -1)
    lost["job"] = found
    named = lost[(lost.job >= 0) & lost.log_job.notna()]
    x = lost[lost.job >= 0].drop_duplicates("job").reset_index(drop=True)
    x = x.join(j[["job_id", "start", "end", "nodes"]], on="job")
    x["loss"] = pd.to_datetime(x.time, unit="s")
    x["incident"] = common.incidents(x.loss)
    common.save(WORK, "theta", x[["job_id", "start", "loss", "end", "nodes", "incident", "node", "code"]],
                {"months of the log": len(glob.glob(f"{WORK}/theta_fatal_*.csv")), "fatal machine checks": len(d), "after dropping repeats within an hour": len(lost),
                 "with a job": int((lost.job >= 0).sum()), "job named by the log": len(named), "job named by the log is the same": int((j.job_id.values[named.job] == named.log_job.astype(int)).sum()),
                 "lost jobs": len(x), "incidents": x.incident.nunique(), "jobs that ended before the machine check": int((x.end < x.loss).sum())})


if STEP == "extract":
    part, of = map(int, sys.argv[4:6]) if len(sys.argv) > 4 else (0, 1)
    extract(sorted(glob.glob(f"{RAW}/ANL-ALCF-HARDWAREERROR-THETA_*.csv.gz"), key=os.path.getsize, reverse=True)[part::of])
else:
    make_list()
