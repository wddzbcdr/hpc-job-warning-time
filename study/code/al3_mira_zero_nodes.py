"""Jobs of Mira without a node count in the public job table: how many, when they were closed, and whether one of them was lost.
usage: al3_mira_zero_nodes.py OUT.csv"""
import glob
import sys

import pandas as pd

J = pd.concat([pd.read_csv(f, usecols=["COBALT_JOBID", "START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED", "LOCATION"], dtype=str)
               for f in sorted(glob.glob("/tmp/alcf/mira/ANL-ALCF-DJC-MIRA_*.csv.gz"))], ignore_index=True)
J = J.dropna(subset=["START_TIMESTAMP", "END_TIMESTAMP", "LOCATION"]).drop_duplicates("COBALT_JOBID")
J["a"], J["e"] = (pd.to_datetime(J[c], format="ISO8601") for c in ("START_TIMESTAMP", "END_TIMESTAMP"))
z = J[J.NODES_USED.astype(float) == 0].sort_values("e")
lost = pd.read_csv("/mnt/project-files/paper2/results/ledger/mira_jobs.csv").job_id.astype(str)
day = z.e.dt.strftime("%Y-%m-%d")
d = z[day == day.mode()[0]]                                              # the day on which most of them were closed
before = J[J.e < d.e.min()].e.max()
quiet = J.e.sort_values()
quiet = quiet[(quiet > d.e.min() - pd.Timedelta("1D")) & (quiet <= d.e.min())]
gap = quiet.diff().max()
o = dict(jobs=len(J), without_nodes=len(z), closed_together=len(d), first=str(d.e.min()), last=str(d.e.max()), seconds=int((d.e.max() - d.e.min()).total_seconds()),
         longest_time_without_a_job_end_on_the_day_before_h=round(gap.total_seconds() / 3600, 2), lost=int(z.COBALT_JOBID.isin(lost).sum()), other_days=";".join(sorted(set(day) - {day.mode()[0]})))
pd.DataFrame([o]).to_csv(sys.argv[1], index=False)
print(pd.Series(o).to_string())
