"""Shared by the programs in this folder: tables of Argonne, incidents, and the files that the programs write.

The programs build the lists of lost jobs a second time, from the public raw files and from the rules in the appendix
"How the lists of lost jobs are built". They share no code with the folder code/ and read nothing from results/;
only compare.py looks at the stored lists."""
import glob

import pandas as pd


def table(raw, name, columns):
    files = sorted(glob.glob(f"{raw}/{name}_*.csv.gz"))
    assert files, f"no files {name} in {raw}"
    return pd.concat([pd.read_csv(f, usecols=columns, dtype=str) for f in files], ignore_index=True)


def jobs(raw, system):
    d = table(raw, f"ANL-ALCF-DJC-{system}", ["COBALT_JOBID", "LOCATION", "START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED"])
    d["start"], d["end"] = pd.to_datetime(d.START_TIMESTAMP, format="ISO8601"), pd.to_datetime(d.END_TIMESTAMP, format="ISO8601")
    d["nodes"], d["job_id"] = d.NODES_USED.astype(float), d.COBALT_JOBID.astype(int)
    return d.sort_values("end", kind="stable").drop_duplicates("job_id", keep="last")


def tasks(raw, system):
    d = table(raw, f"ANL-ALCF-TH-{system}", ["CONTROLSYSTEM_TASKID", "TIME_START", "TIME_END", "COBALT_JOBID"])
    d["task_start"], d["task_end"] = pd.to_datetime(d.TIME_START, format="ISO8601"), pd.to_datetime(d.TIME_END, format="ISO8601")
    d = d.rename(columns={"CONTROLSYSTEM_TASKID": "task"})
    assert d.task.is_unique
    return d


def incidents(times, minutes=30):
    """a new incident starts more than half an hour after the loss before"""
    t = pd.Series(times).sort_values(kind="stable")
    return ((t.diff() > pd.Timedelta(minutes=minutes)).cumsum() + 1).reindex(pd.Series(times).index)


def save(work, system, lost, counts):
    """lost: one row per lost job with job_id, start, loss, end, nodes, incident; counts: name -> number"""
    lost.to_csv(f"{work}/second_{system}.csv", index=False)
    pd.Series(counts, name="value").rename_axis("quantity").to_csv(f"{work}/second_{system}_counts.csv")
    print(system, counts)
