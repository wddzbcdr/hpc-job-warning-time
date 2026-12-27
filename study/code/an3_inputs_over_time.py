"""Do the inputs of the learned models exist in the whole period? (paper, Appendix on the inputs)

Stampede: share of the half-hourly rows with a value, for every raw reading and month, and the last sample with network file system
traffic. Mira and Theta: records of the 30 messages that serve as inputs in the first 30%, up to the cut and in the last 40% of the period.
usage: an3_inputs_over_time.py OUT_DIR      (reads /tmp/work/fresco/feat and /tmp/work/learn, written by m0_features.py and l0_inputs.py)"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

OUT = sys.argv[1]
READINGS = ["cpu", "mem", "memc", "nfs", "blk"]

months, last = [], 0
for path in sorted(glob.glob("/tmp/work/fresco/feat/*.parquet")):
    r = pd.read_parquet(path, columns=["t"] + READINGS)
    have = r.t[r.nfs.notna()]
    last = max(last, have.max() if len(have) else 0)
    months.append({"month": os.path.basename(path)[:7], "rows": len(r), "rows_nfs_total": len(have), **{c: r[c].notna().mean() for c in READINGS}})
pd.DataFrame(months).to_csv(OUT + "/stampede_readings_by_month.csv", index=False)

kinds, dates = [], [dict(system="stampede", quantity="last sample with network file system traffic (UTC)", value=str(pd.Timestamp(last, unit="s")))]
for system in ("mira", "theta"):
    z = np.load(f"/tmp/work/learn/{system}_in.npz")
    meta = json.load(open(f"/tmp/work/x2_{system}_meta.json"))
    hour, message, fatal, names, base = z["eh"], z["m"], z["f"], z["names"], float(z["base"])
    start, end, cut = [(meta[k] - base) / 3600 for k in ("t0", "t1", "cut")]
    part = np.where(hour < start + .30 * (end - start), 0, np.where(hour < cut, 1, 2))
    n = np.stack([np.bincount(message[~fatal & (part == p)], minlength=len(names)) for p in range(3)])
    for i in np.argsort(-n[0])[:30]:
        kinds.append(dict(system=system, message=str(names[i]), first_30=n[0, i], middle=n[1, i], last_40=n[2, i]))
kinds = pd.DataFrame(kinds)
kinds.to_csv(OUT + "/messages_over_time.csv", index=False)
for system, g in kinds.groupby("system"):
    dates.append(dict(system=system, quantity="of the 30 messages, without a record in the last 40%", value=int((g.last_40 == 0).sum())))
    dates.append(dict(system=system, quantity="of the 30 messages, with 1 to 32 records in the last 40%", value=int(g.last_40.between(1, 32).sum())))
    dates.append(dict(system=system, quantity="share of the records of the 30 messages that the ten most frequent hold in the last 40%",
                      value=round(g.last_40[:10].sum() / g.last_40.sum(), 4)))
pd.DataFrame(dates).to_csv(OUT + "/inputs_over_time.csv", index=False)
print(pd.DataFrame(dates).to_string())
