"""Reduce a monthly raw Nagios table to: per node and check, the runs of value > 0 and the runs of the drain flag. usage: nag_compact.py YY-MM"""
import sys, glob, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow as pa
m = sys.argv[1]; f = glob.glob(f"/tmp/work/nag/{m}/**/a_0.parquet", recursive=True)[0]
t = pq.read_table(f, columns=["timestamp", "value", "description", "nagiosdrained", "node"], read_dictionary=["description", "nagiosdrained", "node"]).combine_chunks()
def cod(c): c = t[c].combine_chunks(); c = c.chunk(0) if isinstance(c, pa.ChunkedArray) else c; return c.indices.to_numpy(zero_copy_only=False), c.dictionary.to_pylist()
ts = t["timestamp"].combine_chunks().cast(pa.int64()).to_numpy(zero_copy_only=False) // 1000; v = t["value"].combine_chunks().to_numpy(zero_copy_only=False).astype("i1"); ci, cn = cod("description"); di, dn = cod("nagiosdrained"); ni, nn = cod("node"); ok = np.array([str(x).isdigit() for x in nn])[ni]; nid = np.array([int(x) if str(x).isdigit() else -1 for x in nn])[ni]; dr = np.array([str(x) == "1" for x in dn])[di]
ts, v, ci, dr, nid = ts[ok], v[ok], ci[ok], dr[ok], nid[ok]
bad = (v > 0) | dr; B = pd.DataFrame(dict(node=nid[bad].astype("i2"), t=ts[bad], check=pd.Categorical.from_codes(ci[bad], cn), v=v[bad], dr=dr[bad])); B.to_parquet(f"/tmp/work/nag/bad_{m}.parquet")
one = ci == cn.index("batchs::client::state"); K = pd.DataFrame(dict(node=nid[one].astype("i2"), t=ts[one], v=v[one], dr=dr[one])); K.to_parquet(f"/tmp/work/nag/state_{m}.parquet"); print(m, "rows", len(ts), "bad or drained", len(B), "state rows", len(K), "slots", K.t.nunique(), "drained share", round(float(K.dr.mean()), 4), flush=True)
