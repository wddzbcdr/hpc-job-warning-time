"""Descriptive: how many warnings each model gave in the 24 hours before the large outages of Marconi100, at one notification per day.
Outages: incidents of the scored blocks with at least 100 lost nodes, and the one of 5 January 2022 (incident 106).
``as_many``: share of all 24-hour windows of the same block (one per hour) that hold at least as many warnings.
usage: ag5_before_outages.py TABLES OUT.csv"""
import sys

import numpy as np
import pandas as pd

T, OUT = sys.argv[1:3]
read = lambda name: pd.read_parquet(f"{T}/marconi100_{name}.parquet")
lost, blocks, DAY = read("losses"), read("blocks").set_index("block"), 86400.0
size = lost.groupby("inc").agg(first=("S", "min"), nodes=("unit", "nunique"), jobs=("job", "nunique"))
block_of = lambda t: next((b for b in blocks.index if blocks.start[b] <= t < blocks.stop[b]), None)
rows = []
for inc in size.index[(size.nodes >= 100) | (size.index == 106)]:
    t0, b = size["first"][inc], block_of(size["first"][inc])
    if b is None:
        print("not in a scored block:", inc, pd.Timestamp(t0, unit="s"), size.nodes[inc], "nodes")
        continue
    fold, part = (b, "t") if b > blocks.index.min() else (b + 1, "v")            # the first block serves only as evidence
    for seed in range(3):
        alerts = read(f"alerts_seed{seed}")
        g = alerts[(alerts.fold == fold) & (alerts.part == part) & (alerts.budget == 1)]
        for model in "ABC":
            t = np.sort(g.t[(g["set"] == model) & (g.t >= blocks.start[b]) & (g.t < blocks.stop[b])].values.astype(float))
            count = lambda end: np.searchsorted(t, end) - np.searchsorted(t, end - DAY)
            n, ends = count(t0), np.arange(blocks.start[b] + DAY, blocks.stop[b], 3600.0)
            rows.append(dict(incident=inc, first_loss=pd.Timestamp(t0, unit="s"), nodes=size.nodes[inc], jobs=size.jobs[inc], block=b, part=part, seed=seed, model=model,
                             warnings_24h=int(n), warnings_in_block=len(t), as_many=np.mean([count(e) >= n for e in ends])))
rows = pd.DataFrame(rows)
rows.to_csv(OUT, index=False)
print(rows.round(3).to_string())
