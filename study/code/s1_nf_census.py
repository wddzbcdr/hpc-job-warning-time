"""Census of NODE_FAIL jobs in the raw job tables: month, distinct end times, size, columns available."""
import glob, re, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
L = []
for f in sorted(glob.glob("/tmp/work/raw/*/**/a_0.parquet", recursive=True)):
    if "job_table" not in f: continue
    m = re.search(r"year_month=([\d-]+)", f)[1]; p = pq.ParquetFile(f)
    if m in ("20-05", "22-05"): print(m, [(c.name, str(c.type)) for c in p.schema_arrow])
    d = p.read().to_pandas(); d["month"] = m; L.append(d[d.job_state == "NODE_FAIL"]); print(m, len(d), "NODE_FAIL", (d.job_state == "NODE_FAIL").sum(), "states", d.job_state.value_counts().to_dict())
D = pd.concat(L); D.to_parquet("/tmp/work/nf_raw_all.parquet"); print(len(D)); print(D.describe(include="all").T.iloc[:, :6].to_string())
