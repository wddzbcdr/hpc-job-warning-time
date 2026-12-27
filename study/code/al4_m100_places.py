"""Do the jobs of Marconi100 run where our tables put them? The readings of a node name no job. If the place is right, the activity of a node has to change
when one of its own jobs starts or ends, more than at the starts and ends of the jobs of any other node.

For one month, the share of idle processor time is averaged over five minutes for every node. The size of its change across a five-minute slot is
correlated with the slots in which a job starts or ends on a node, for all pairs of nodes. Jobs on several nodes start and end together, so some other
nodes also fit well.

usage: al4_m100_places.py cpu_idle.parquet JOB_ROWS.parquet NODES.txt YYYY-MM OUT.csv
the first file is year_month=YY-MM/plugin=ganglia_pub/metric=cpu_idle/a_0.parquet of the public archive, JOB_ROWS is data/tables/marconi100_job_rows.parquet
(places are numbers of labelled nodes), NODES.txt is verify/second_lists/marconi100_labelled_nodes.txt"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

IDLE, ROWS, NODES, MONTH, OUT = sys.argv[1:6]
STEP = 300
nodes = np.loadtxt(NODES, dtype=int)
start = pd.Timestamp(f"{MONTH}-01").timestamp()
n = int((pd.Timestamp(f"{MONTH}-01") + pd.offsets.MonthBegin(1)).timestamp() - start) // STEP
total, count = np.zeros((1000, n)), np.zeros((1000, n))
f = pq.ParquetFile(IDLE)
for g in range(f.metadata.num_row_groups):
    d = f.read_row_group(g, columns=["timestamp", "node", "value"]).to_pandas()
    t = pd.to_datetime(d.timestamp, utc=True).dt.tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy() / 1e9
    k = ((t - start) // STEP).astype(int)
    v, u = pd.to_numeric(d.value, errors="coerce").to_numpy(float), d.node.astype(int).to_numpy()
    ok = (k >= 0) & (k < n) & np.isfinite(v) & (u < 1000)
    np.add.at(total, (u[ok], k[ok]), v[ok])
    np.add.at(count, (u[ok], k[ok]), 1)
idle = np.where(count > 0, total / np.maximum(count, 1), np.nan)[nodes]          # one row for every labelled node
change = np.full(idle.shape, np.nan)
change[:, 1:-1] = np.abs(idle[:, 2:] - idle[:, :-2])

jobs = pq.read_table(ROWS, columns=["unit", "a", "e"]).to_pandas()
edge = np.zeros(idle.shape)
for t in (jobs.a.to_numpy(float), jobs.e.to_numpy(float)):
    k = np.floor((t - start) / STEP).astype(int)
    ok = (k >= 0) & (k < n)
    edge[jobs.unit.to_numpy()[ok], k[ok]] = 1

seen = np.isfinite(change)
use = np.flatnonzero((seen.mean(1) > .3) & ((edge * seen).sum(1) >= 20))          # nodes with readings and at least 20 starts or ends
x = np.where(seen, change, 0)[use]
w = seen[use].astype(float)
m = w.sum(1)
dev = np.where(seen[use], x - (x.sum(1) / m)[:, None], 0)
sd = np.sqrt((dev ** 2).sum(1) / m)
share = w @ edge.T / m[:, None]
with np.errstate(invalid="ignore", divide="ignore"):
    r = dev @ edge.T / m[:, None] / (sd[:, None] * np.sqrt(share * (1 - share)))
r = np.nan_to_num(r, nan=-1)
own = r[np.arange(len(use)), use]
rank = (r > own[:, None]).sum(1)
at = (x * edge[use]).sum(1) / (w * edge[use]).sum(1)
other = (x * (1 - edge[use])).sum(1) / (w * (1 - edge[use])).sum(1)
o = dict(month=MONTH, labelled_nodes=len(nodes), nodes_tested=len(use), own_jobs_fit_best=int((rank == 0).sum()), own_jobs_among_best_five=int((rank < 5).sum()), worst_rank=int(rank.max()) + 1,
         median_correlation_own=round(float(np.median(own)), 3), smallest_correlation_own=round(float(own.min()), 3), median_correlation_others=round(float(np.median(r[r > -1])), 3),
         change_at_own_edges_pp=round(float(np.median(at)), 2), change_elsewhere_pp=round(float(np.median(other)), 2), smallest_ratio=round(float((at / other).min()), 2))
pd.DataFrame([o]).to_csv(OUT, index=False)
print(pd.Series(o).to_string())
q = np.flatnonzero(rank > 0)
print([(int(nodes[use[i]]), int(nodes[r[i].argmax()]), int(rank[i]) + 1, round(float(own[i]), 2), round(float(r[i].max()), 2)) for i in q][:20])
