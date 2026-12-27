"""Lost jobs of Stampede from the public monthly archives of FRESCO.

usage: stampede.py extract WORK [PART OF]     downloads one month after the other (8.4 GB in all) and keeps what the list needs
       stampede.py list WORK                  makes the lists of lost jobs

The archives hold a sample of every node of a job about every ten minutes. Slurm restarted some jobs under the same number, so a
job is identified by its number and its start."""
import glob
import io
import json
import os
import subprocess
import sys
import time
import zipfile

import pandas as pd

import common

STEP, WORK = sys.argv[1:3]
SITE = "https://www.frescodata.xyz/api/bulk-download/archives"


def get(address, target):
    for wait in (5, 20, 60, 0):
        if subprocess.run(["curl", "-sSfL", "--max-time", "600", "-o", target, address]).returncode == 0:
            return
        time.sleep(wait)
    raise SystemExit("cannot download " + address)


def extract(part, of):
    get(SITE, f"{WORK}/archives_{part}.json")
    months = sorted(x["name"][:7] for x in json.load(open(f"{WORK}/archives_{part}.json")))
    for m in [m for m in months if m < "2018-05"][part::of]:                                # Stampede stopped in April 2018
        if os.path.exists(f"{WORK}/stampede_nodes_{m}.parquet"):
            continue
        z = f"{WORK}/{m}.zip"
        get(f"{SITE}/download-archive?name={m}.zip", z)
        jobs, nodes = [], []
        with zipfile.ZipFile(z) as a:
            for n in a.namelist():
                if n.endswith("_S.parquet"):                                                 # _S: Stampede
                    d = pd.read_parquet(io.BytesIO(a.read(n)), columns=["time", "start_time", "end_time", "nhosts", "host", "jid", "exitcode"])
                    d = d[d.exitcode == "NODE_FAIL"].astype({"host": str, "jid": str})
                    jobs.append(d[["jid", "start_time", "end_time", "nhosts"]].drop_duplicates())
                    nodes.append(d.groupby(["jid", "start_time", "host"]).time.agg(["max", "size"]).reset_index())
        os.remove(z)
        if jobs:
            pd.concat(jobs).drop_duplicates().to_parquet(f"{WORK}/stampede_jobs_{m}.parquet")
            pd.concat(nodes).to_parquet(f"{WORK}/stampede_nodes_{m}.parquet")
        print(m, "files of Stampede", len(jobs), "jobs that ended as NODE_FAIL", sum(map(len, jobs)), flush=True)


def make_list():
    read = lambda name: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{WORK}/stampede_{name}_*.parquet"))])
    run = ["jid", "start_time"]
    j = read("jobs").drop_duplicates()
    assert not j.duplicated(run).any()
    n = read("nodes").groupby(run + ["host"], as_index=False).agg(last=("max", "max"), samples=("size", "sum"))
    x = n.merge(j, on=run)
    x["nodes"] = x.nhosts.clip(lower=1)                                                      # a recorded number of 0 is read as one node
    g = x.groupby(run)
    x["latest"], x["sampled"] = g["last"].transform("max"), g["last"].transform("size")
    minutes = lambda d: d.dt.total_seconds() / 60
    silent = (minutes(x.end_time - x["last"]) >= 12) & ((minutes(x.latest - x["last"]) >= 10) | (x.sampled == 1))
    lost = x[(x.nodes == 1) | silent].copy()
    lost["incident"] = common.incidents(lost["last"])
    one = lost.sort_values("last", kind="stable").drop_duplicates(run).set_index(run)
    job = g.agg(end=("end_time", "first"), recorded=("nhosts", "first"), nodes=("nodes", "first"), hosts=("host", "size"), latest=("latest", "first")).reset_index().set_index(run)
    job["loss"], job["incident"] = one["last"].reindex(job.index), one.incident.reindex(job.index)
    job["work_loss"] = job.loss.fillna(job.latest)
    job.loc[job.work_loss <= job.index.get_level_values("start_time"), "work_loss"] = pd.NaT
    job["work_incident"] = common.incidents(job.work_loss.dropna()).reindex(job.index)
    hours = (job.end - job.index.get_level_values("start_time")).dt.total_seconds() / 3600
    clock = job[(job.recorded == 1) & (hours >= .5)]                                         # the delays use jobs recorded with exactly one node
    job = job.reset_index().rename(columns={"start_time": "start"})
    job["job_id"] = job.jid.str.extract(r"(\d+)")[0].astype(int)
    assert job.job_id.is_unique
    common.save(WORK, "stampede", job[["job_id", "start", "loss", "end", "nodes", "hosts", "incident", "work_loss", "work_incident"]],
                {"months with samples": len(glob.glob(f"{WORK}/stampede_jobs_*.parquet")), "jobs that ended as NODE_FAIL": len(job), "recorded with 0 nodes": int((job.recorded == 0).sum()),
                 "recorded with one node, samples of two": int(((job.recorded == 1) & (job.hosts > 1)).sum()), "lost nodes": len(lost), "jobs with a lost node": int(job.loss.notna().sum()),
                 "incidents": int(job.incident.nunique()), "jobs that lost work": int(job.work_loss.notna().sum()), "incidents with lost work": int(job.work_incident.nunique()),
                 "one node, 30 minutes or more": len(clock), "their incidents (recorded ends)": int(common.incidents(clock["end"]).nunique())})


if STEP == "extract":
    extract(*map(int, sys.argv[3:5])) if len(sys.argv) > 3 else extract(0, 1)
else:
    make_list()
