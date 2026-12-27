"""Lost jobs of Mira and Intrepid from the public event, task and job tables of the Argonne Leadership Computing Facility.

usage: mira_intrepid.py mira|intrepid RAW WORK     RAW: folder with ANL-ALCF-{RE,TH,DJC}-<SYSTEM>_*.csv.gz

A task is lost by the first fatal event that names it, belongs to a hardware category and lies between its recorded start
and end; on Mira the control action must contain END_JOB. A job is lost with its first lost task."""
import csv
import glob
import subprocess
import sys

import pandas as pd

import common

SYSTEM, RAW, WORK = sys.argv[1:4]
NOT_HARDWARE = {"mira": {"Software_Error", "Process", "Job", "Block", "ELF_Image"},
                "intrepid": {"bg_subcomp_linux", "_bgp_unit_ciod", "_bgp_unit_kernel", "_bgp_unit_cns"}}[SYSTEM]
RECORD, MESSAGE, CATEGORY, SEVERITY, TIME, TASK, ACTION = 0, 1, 2, 4, 5, 6, 12                    # columns of the event table

rows, unreadable = [], 0
for f in sorted(glob.glob(f"{RAW}/ANL-ALCF-RE-{SYSTEM.upper()}_*.csv.gz")):
    p = subprocess.Popen(f"zcat '{f}' | LC_ALL=C grep -a '\"FATAL *\"'", shell=True, stdout=subprocess.PIPE, text=True, errors="replace")
    for r in csv.reader(p.stdout):
        if len(r) != 17:
            unreadable += 1
        elif r[SEVERITY].strip() == "FATAL" and r[TASK].strip() and r[CATEGORY].strip() not in NOT_HARDWARE \
                and (SYSTEM == "intrepid" or "END_JOB" in r[ACTION]):
            rows.append([r[k].strip() for k in (RECORD, MESSAGE, CATEGORY, TIME, TASK)])
    p.wait()
event = pd.DataFrame(rows, columns=["record", "message", "category", "time", "task"])
event["loss"], event["record"] = pd.to_datetime(event.time, format="ISO8601"), event.record.astype(int)

task, job = common.tasks(RAW, SYSTEM.upper()), common.jobs(RAW, SYSTEM.upper())
m = event.merge(task, on="task", how="left")
hit = m[(m.loss >= m.task_start) & (m.loss <= m.task_end)].sort_values(["loss", "record"]).drop_duplicates("task")
x = hit.merge(job, on="COBALT_JOBID", how="left")
lost = x[x.start.notna()].sort_values("loss", kind="stable").drop_duplicates("job_id").reset_index(drop=True)
lost["incident"], lost["job_id"] = common.incidents(lost.loss), lost.job_id.astype(int)
common.save(WORK, SYSTEM, lost[["job_id", "start", "loss", "end", "nodes", "incident", "record", "message", "category", "task"]],
            {"unreadable lines": unreadable, "fatal hardware events that name a task": len(event), "tasks named": event.task.nunique(),
             "tasks named without a record": m[m.task_start.isna()].task.nunique(), "lost tasks": len(hit),
             "lost tasks without a job record": int(x.start.isna().sum()), "lost jobs": len(lost), "incidents": lost.incident.nunique()})
