"""Addendum AE, step 4: why nodes of Marconi100 have no score on some days.

The public replay of the earlier audit scores a node only in weeks whose job table is nearly complete: jobs that the scheduler's log shows but
the table lacks hold at most 5% of the nodes, and the log has at least 100 finished jobs. Lists every week that touches a block with the days
that have a scorable node and the two numbers of the rule.
usage: ao3_weeks_kept.py TABLES QUALITY.parquet OUT.csv      (QUALITY: results/quality2.parquet of the replay's public repository)"""
import sys

import numpy as np
import pandas as pd

tables, quality, out = sys.argv[1:4]
blocks = pd.read_parquet(f"{tables}/marconi100_blocks.parquet").set_index("block")
slots = pd.read_parquet(f"{tables}/marconi100_slots.parquet")
week = lambda t: (np.asarray(t) // 86400 + 3) // 7                                     # weeks since 1970 that begin on a Monday
q = pd.read_parquet(quality).set_index("week")
rows = []
for b, x in blocks.iterrows():
    days = slots[slots.block == b].groupby(lambda i: 0).t.apply(lambda t: pd.Series(week(t - 1)).value_counts()).droplevel(0) / 96
    for w in range(int(week(x.start)), int(week(x.stop - 1)) + 1):
        rows.append(dict(block=int(b), week=w, monday=str(pd.Timestamp((w * 7 - 3) * 86400, unit="s"))[:10], days_with_data=round(float(days.get(w, 0)), 2),
                         finished_jobs_in_the_log=q.ev.get(w, np.nan), share_of_nodes_in_absent_jobs=q["share"].get(w, np.nan)))
d = pd.DataFrame(rows)
d.to_csv(out, index=False)
kept = d.groupby("week").agg(days=("days_with_data", "sum"), share=("share_of_nodes_in_absent_jobs", "first"), jobs=("finished_jobs_in_the_log", "first"), test=("block", "max"))
kept = kept[kept.test >= 153]
a, b = kept[kept.days > 0], kept[kept.days == 0]
print("weeks that touch the test blocks", len(kept), "| with a scorable node", len(a), "largest share", round(a.share.max(), 3), "| without", len(b), "smallest share", round(b.share.min(), 3), "no share", b.share.isna().sum())
