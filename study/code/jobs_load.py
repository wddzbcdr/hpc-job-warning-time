"""One raw monthly job table -> node-level rows (job, node, start, end, state, number of nodes, requested time)."""
import sys, re, glob, numpy as np, pandas as pd, pyarrow.parquet as pq
m = sys.argv[1]
f = glob.glob(f"/tmp/work/raw/{m}/*/plugin=job_table/*/a_0.parquet")[0]
d = pq.read_table(f, columns=["job_id", "start_time", "end_time", "submit_time", "nodes", "num_nodes", "job_state", "user_id", "time_limit_str", "partition"]).to_pandas()
raw = len(d); d = d[d.start_time.notna() & d.end_time.notna() & d.nodes.notna()].drop_duplicates(["job_id", "start_time"]).reset_index(drop=True)
sec = lambda s: s.astype("datetime64[s, UTC]").astype("int64").values
a, e = sec(d.start_time), sec(d.end_time)
L = [np.fromstring(x.strip("[]").replace("'", ""), int, sep=",") if "'" not in x else np.array(re.findall(r"\d+", x), int) for x in d.nodes.values]
n = np.array([len(x) for x in L]); N = np.concatenate(L); r = np.repeat(np.arange(len(d)), n)
o = pd.DataFrame(dict(job=d.job_id.values[r].astype("i8"), node=N.astype("i4"), a=a[r], e=e[r], state=pd.Categorical(d.job_state.values[r]), nn=n[r].astype("i4"), user=d.user_id.values[r], limit=d.time_limit_str.values[r], part=d.partition.values[r]))
o = o[(o.e > o.a) & (o.node < 1000)]; o["month"] = m
o.to_parquet(f"/tmp/work/jobs_{m}.parquet"); print(m, raw, len(d), len(o), int((d.job_state == "NODE_FAIL").sum()), flush=True)
