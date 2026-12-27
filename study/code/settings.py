"""Cost of a checkpoint and interval of the scheduled checkpoints, one place for all scripts (addenda Y1, Y2 and Z). Both come from the toolkit.

cost(system, share, scheme)          minutes of a checkpoint as a function of the nodes of the job
hours(system, share, scheme, block)  best single interval in hours from the data before the later part of the period; on
                                     Marconi100 before the test block, or before the last 40% of the period without a block
Systems: marconi100 (or m100), mira, theta, intrepid, stampede."""
import json
import os
import sys
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "toolkit")
sys.path[:0] = [KIT, KIT + "/examples"]
import jobclock as jc
import pandas as pd
import systems

TABLES = os.environ.get("PAPER2_TABLES", os.path.join(ROOT, "data", "tables")).rstrip("/") + "/"               # reduced tables
RESULTS = os.environ.get("PAPER2_RESULTS", os.path.join(ROOT, "results")).rstrip("/") + "/"                   # results that later steps read
OUT = os.environ.get("PAPER2_OUT", "/tmp/work/new/").rstrip("/") + "/"                                         # where scripts write new results
read = lambda name: pd.read_parquet(f"{TABLES}{name}.parquet")
full = lambda system: {"m100": "marconi100"}.get(system.lower(), system.lower())


def cost(system, share=systems.SHARE, scheme=None):
    return systems.checkpoint(full(system), scheme, share)


@lru_cache(None)
def data(system):
    """jobs, losses of jobs for the bill, start of the records of losses, end of the first part"""
    jobs = read(system + "_jobs")
    if system == "marconi100":
        first, last = jobs.a.min(), jobs.e.max()
        return jobs, read("marconi100_losses").sort_values("S").drop_duplicates("job"), -float("inf"), first + .6 * (last - first)
    meta = json.load(open(f"{TABLES}{system}_meta.json"))
    lost = read(system + ("_lost_jobs" if system == "stampede" else "_losses"))
    return jobs, lost[lost.a.notna()], meta.get("t0", -float("inf")) if system != "stampede" else -float("inf"), meta["cut"]


@lru_cache(None)
def hours(system, share=systems.SHARE, scheme=None, block=None):
    jobs, lost, since, before = data(full(system))
    if block is not None:
        before = read("marconi100_blocks").set_index("block").start[block]
    return systems.interval(jobs, lost, before, cost(system, share, scheme), since) / 60


if __name__ == "__main__":
    for s in ("mira", "theta", "intrepid", "stampede"):
        print(s, {f: hours(s, f) for f in (.1, .3, 1.)})
    for c in ("partner", "shared", "local"):
        print("marconi100", c, "before the last 40%", {f: hours("m100", f, c) for f in (.1, .3, 1.)}, "by block",
              [hours("m100", .3, c, b) for b in range(153, 159)])
