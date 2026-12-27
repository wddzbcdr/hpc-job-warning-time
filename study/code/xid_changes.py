"""All changes of the last-XID field, per node and GPU, at the raw 20-second resolution. usage: xid_changes.py YY-MM"""
import sys, glob, re, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
m = sys.argv[1]; O = []
for f in sorted(glob.glob(f"/tmp/work/gpu/{m}/**/metric=Gpu?_xid_errors/a_0.parquet", recursive=True)):
    g = int(re.search(r"Gpu(\d)_xid", f)[1]); p = pq.ParquetFile(f, read_dictionary=["node"]); last = {}
    for i in range(p.metadata.num_row_groups):
        t = p.read_row_group(i, columns=["timestamp", "value", "node"]); ts = t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False) // 1000; v = t["value"].combine_chunks().to_numpy(zero_copy_only=False)
        d = t["node"].combine_chunks(); d = d.chunk(0) if isinstance(d, pa.ChunkedArray) else d; nd = np.array([int(x) for x in d.dictionary.to_pylist()])[d.indices.to_numpy(zero_copy_only=False)]
        if (np.diff(nd) != 0).sum() > 5000 or not (np.diff(ts)[np.diff(nd) == 0] >= 0).all(): o = np.lexsort((ts, nd)); ts, v, nd = ts[o], v[o], nd[o]
        b = np.flatnonzero(np.r_[True, (nd[1:] != nd[:-1]) | (v[1:] != v[:-1])]); e = np.r_[b[1:], len(nd)] - 1
        O.append(pd.DataFrame(dict(node=nd[b], gpu=g, t1=ts[b], t2=ts[e], v=v[b])))
X = pd.concat(O).sort_values(["node", "gpu", "t1"]); X["prev"] = X.groupby(["node", "gpu"]).v.shift(); C = X[X.prev.notna() & (X.v != X.prev)][["node", "gpu", "t1", "prev", "v"]]; C.to_parquet(f"/tmp/work/pages/xid_{m}.parquet"); X.to_parquet(f"/tmp/work/pages/xidruns_{m}.parquet"); print(m, "changes", len(C), "nodes", C.node.nunique(), C[C.v > 0].v.value_counts().head(12).to_dict())
