"""How sure is the precision from which a warning pays for itself (v8_breakeven.py)?  Same data, same formula: mean cost of one checkpoint
divided by the mean work that a correct warning saves; the incidents behind the second mean are drawn again, the cost stays as it is.
usage: v10_breakeven_interval.py OUT.csv [repetitions]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json

import numpy as np
import pandas as pd
from settings import TABLES, cost, hours, read
import jobclock as jc

OUT_FILE, REPEAT = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 10000
rng = np.random.default_rng(2713)
out = []
for system in ("marconi100", "stampede", "mira", "theta", "intrepid"):
    jobs = read(system + "_jobs")
    if system == "marconi100":                                                       # everything before the last test block
        cut = read("marconi100_blocks").set_index("block").start[158]
        lost, jobs = read("marconi100_losses").drop_duplicates("job"), jobs[jobs.a < cut]
        lost = lost[lost.S < cut]
    else:
        meta = json.load(open(f"{TABLES}{system}_meta.json"))
        first = meta["start"] if system == "stampede" else meta["t0"]
        lost = read(system + ("_lost_jobs" if system == "stampede" else "_losses"))
        lost = lost[(lost.S >= first) & (lost.S < meta["cut"])]
        jobs = jobs[(jobs.a < meta["cut"]) & ((jobs.a >= first) | (system != "stampede"))]
    lost = lost[lost.a.notna()]
    if "inc" not in lost:
        lost = lost.assign(inc=jc.incidents(lost.S.values))
    for share in (.1, .3, 1.):
        minutes, every = cost(system, share), 60 * hours(system, share, None, 158 if system == "marconi100" else None)
        row = dict(share=share, system=system, hours=every / 60, incidents=lost.inc.nunique())
        for name, safe in (("without", None), ("with_schedule", every)):
            whole = jc.break_even(lost, jobs, minutes, safe_every=safe)
            each = np.array([jc.break_even(d, jobs.iloc[:1], minutes, safe_every=safe)["benefit"] for _, d in lost.groupby("inc")])
            assert np.isclose(each.mean(), whole["benefit"]), (system, share, name, each.mean(), whole["benefit"])
            some = whole["cost"] / each[rng.integers(0, len(each), (REPEAT, len(each)))].mean(1)
            row.update({name: 100 * whole["precision"], name + "_low": 100 * np.quantile(some, .025), name + "_high": 100 * np.quantile(some, .975)})
        out.append(row)
d = pd.DataFrame(out)
d.to_csv(OUT_FILE, index=False)
print(d.round(2).to_string(index=False))
