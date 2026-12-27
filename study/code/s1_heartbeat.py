"""High-rate heartbeat around each interruption. usage: s1_heartbeat.py YY-MM metric
Every record of one Ganglia metric is a sign of life of the node's operating system. For each node of a NODE_FAIL job: sampling interval, the gap around the recorded end, and the next boot time."""
import sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
m, met = sys.argv[1:3]; L = pd.read_parquet("/tmp/work/s1_lag_raw.parquet"); D = pd.read_parquet("/tmp/work/nf_raw_all.parquet").drop_duplicates(["job_id", "start_time", "end_time"]).reset_index(drop=True)
import re
L["N"] = [np.array(re.findall(r"\d+", x), int) for x in D.nodes]; q = L[L.month == m]; Q = q[["i", "e", "inc", "N", "hi", "lo", "run"]].explode("N").rename(columns={"N": "node"}); Q = Q[Q.node.notna()]; need = sorted(set(Q.node.astype(int)))
f = glob.glob(f"/tmp/work/sysraw/{m}/**/metric={met}/a_0.parquet", recursive=True)[0]; p = pq.ParquetFile(f, read_dictionary=["node"]); A = []
for i in range(p.metadata.num_row_groups):
    t = p.read_row_group(i, columns=["timestamp", "value", "node"]); d = t["node"].combine_chunks(); d = d.chunk(0) if isinstance(d, pa.ChunkedArray) else d; nm = d.dictionary.to_pylist(); lut = np.array([int(x) if str(x).isdigit() else -1 for x in nm]); nd = lut[d.indices.to_numpy(zero_copy_only=False)]
    ok = np.isin(nd, need)
    if ok.any(): A.append(pd.DataFrame(dict(node=nd[ok], t=t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False)[ok] / 1000, v=np.asarray(t["value"].combine_chunks().to_numpy(zero_copy_only=False), float)[ok])))
A = pd.concat(A).sort_values(["node", "t"]); A.to_parquet(f"/tmp/work/hb_{met}_{m}.parquet"); g = A.groupby("node").t.diff(); print(m, met, "rows kept", len(A), "nodes", A.node.nunique(), "interval s quantiles 1/50/90/99/99.9", np.nanquantile(g, [.01, .5, .9, .99, .999]).round(1).tolist())
