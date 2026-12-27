"""Addendum AE, step 1: the time for which the records of Marconi100 and Stampede hold data.

Marconi100: the 15-minute slots of every block in which at least one node could be scored (tables/marconi100_slots.parquet); their number divided by
96 must be the column `days` of marconi100_blocks.parquet. Stampede: 10-minute slots with a sample, divided by 144, added to stampede_meta.json
as days_with_data (whole period), days_selection_with_data and days_later_with_data.
usage: ao1_days_with_data.py SCORES.npz TABLES      (SCORES: the scores of one seed, /tmp/work/b4_seed0.npz; samples: /tmp/work/fresco)"""
import glob
import json
import sys

import numpy as np
import pandas as pd

SCORES, TABLES = sys.argv[1:3]
sys.path.insert(0, "/tmp/work/code")
from common import T, block, t0                                      # slots per node, block of every slot, first slot

slot = np.unique(np.load(SCORES)["key"] % T)
slots = pd.DataFrame(dict(block=block[slot].astype(int), t=(slot + t0 + 1) * 900.0))
blocks = pd.read_parquet(f"{TABLES}/marconi100_blocks.parquet").set_index("block")
slots = slots[slots.block.isin(blocks.index)].reset_index(drop=True)
n = slots.groupby("block").size() / 96
assert np.allclose(n, blocks.days) and np.allclose(slots.groupby("block").t.min(), blocks.start) and np.allclose(slots.groupby("block").t.max(), blocks.stop)
for seed in range(3):
    a = pd.read_parquet(f"{TABLES}/marconi100_alerts_seed{seed}.parquet", columns=["t", "block"]).drop_duplicates()
    a = a[a.block.isin(blocks.index)]
    assert a.t.isin(slots.t).all(), "every warning falls on a slot with data"
slots.to_parquet(f"{TABLES}/marconi100_slots.parquet", index=False)
print(pd.DataFrame(dict(days_with_data=n, calendar=(blocks.stop - blocks.start) / 86400)).round(1).to_string())

meta = json.load(open(f"{TABLES}/stampede_meta.json"))
s = np.unique(np.concatenate([pd.read_parquet(f, columns=["slot"]).slot.unique() for f in sorted(glob.glob("/tmp/work/fresco/S_*_slots.parquet"))])) * 600.0
count = lambda a, b: float(((s >= a) & (s < b)).sum() / 144)
meta.update(days_with_data=count(meta["t0"], meta["t1"]), days_selection_with_data=count(meta["start"], meta["cut"]), days_later_with_data=count(meta["cut"], meta["t1"]))
json.dump(meta, open(f"{TABLES}/stampede_meta.json", "w"))
print(meta)
