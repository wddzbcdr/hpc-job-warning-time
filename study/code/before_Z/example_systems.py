"""What one checkpoint costs on the five systems with predictors, and which interval jobs would use without them.

A checkpoint must be readable after the node is gone. Four systems write to a shared file system. Marconi100 has local
disks, so its main scheme writes every node's data twice, on the node and on a partner node ("partner"). "shared" writes to
a shared file system of 50 GB/s. "local" keeps the only copy on the node that may fail: it is a lower bound of the cost,
not a scheme from which a job could restart.

The interval is chosen by ``jobclock.best_interval`` from data that end before the period in which it is used."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jobclock as jc

SHARE = 0.3                                                          # share of the node memory that is written
#            memory GB per node, GB/s per link, GB/s of the file system, nodes per link, copies on local disks
HARDWARE = {"marconi100": {"partner": (320, 2, np.inf, 1, 2), "shared": (320, 2, 50, 1, 1), "local": (320, 2, np.inf, 1, 1)},
            "mira": {"shared": (16, 4, 240, 128, 1)},
            "theta": {"shared": (208, 1, 172, 1, 1)},
            "intrepid": {"shared": (2, 1.25, 84, 64, 1)},
            "stampede": {"shared": (32, 1, 150, 1, 1)}}
MAIN = {s: next(iter(v)) for s, v in HARDWARE.items()}


def checkpoint(system, scheme=None, share=SHARE):
    """Minutes of one checkpoint of a job as a function of its nodes."""
    memory, link, total, nodes, copies = HARDWARE[system][scheme or MAIN[system]]
    return jc.checkpoint_minutes(memory, link, total, share=share, nodes_per_link=nodes, copies=copies)


def interval(jobs, losses, before, cost, since=-np.inf):
    """Best single interval in minutes from the jobs that started and the losses that happened before a time.

    ``since``: start of the period in which losses are recorded; earlier jobs would add cost but no losses."""
    return jc.best_interval(jobs[(jobs.a >= since) & (jobs.a < before)], losses[(losses.S >= since) & (losses.S < before)], cost)
