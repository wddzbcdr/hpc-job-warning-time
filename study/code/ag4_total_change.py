"""By how much the deployments of the event standard change what node failures and checkpoints cost together on Marconi100.
Total cost of the test blocks with the best interval of each block (schedule plus lost work), and the change when the extra
checkpoints and the work that they keep are added. Random units: means of the replays.
usage: ag4_total_change.py TABLES REPLAY_DIR OUT.csv"""
import sys

from pathlib import Path

KIT = Path(__file__).resolve().parents[1] / "toolkit"
sys.path[:0] = [str(KIT), str(KIT / "examples")]
import jobclock as jc
import systems

import pandas as pd

T, REPLAY, OUT = sys.argv[1:4]
read = lambda name: pd.read_parquet(f"{T}/marconi100_{name}.parquet")
jobs, lost, blocks = read("jobs"), read("losses"), read("blocks").set_index("block")
jobs = jobs[(jobs.e > jobs.a) & (jobs.nodes > 0)]
lost = lost[lost.S > lost.a].sort_values("S").drop_duplicates("job")
cost = systems.checkpoint("marconi100")

base = 0.0
for block in range(153, 159):
    start, stop = blocks.start[block], blocks.stop[block]
    interval = systems.interval(jobs, lost, start, cost)
    used, spent, gone = jc.schedule_cost(jobs[(jobs.a >= start) & (jobs.a < stop)], lost[lost.block == block], cost, interval)
    base += spent + gone
    print(f"block {block}: interval {interval / 60:g} h, schedule {spent:,.0f}, lost {gone:,.0f} node-hours")
print(f"schedule and lost work together: {base:,.0f} node-hours")

rows = []
for seed in range(3):
    d = pd.read_csv(f"{REPLAY}/later_m100_seed{seed}_free.csv").query("standard == 'events' and alerts > 0")
    for budget, g in d.groupby(d.choice.str.split("|").str[1].astype(float)):
        rows.append(dict(seed=seed, budget=budget, deployments=len(g), saved=g.saved.sum(), spent=g.spent.sum(), base=base,
                         change=100 * (g.spent.sum() - g.saved.sum()) / base, random_change=100 * (g.random_spent.sum() - g.random_saved.sum()) / base))
rows = pd.DataFrame(rows)
rows.to_csv(OUT, index=False)
print(rows.round(2).to_string())
