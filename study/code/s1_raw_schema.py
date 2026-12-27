"""Raw Nagios scheduler check: columns, state codes, soft/hard states, and agreement of the raw snapshot with the released label."""
import glob, sys, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
f = glob.glob(f"/tmp/work/nag/22-05/**/a_0.parquet", recursive=True)[0]
print(pq.ParquetFile(f).schema_arrow)
t = pq.read_table(f, filters=[("description", "==", "batchs::client::state")]).to_pandas()
print(len(t)); print(t.groupby(["value", "state_type"], observed=True).size()); print(t.host_group.value_counts().head())
