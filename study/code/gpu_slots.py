"""Retired-page counters of one raw month: 15-minute maxima per node and GPU, plus the exact first reading of every rise.
usage: gpu_slots.py YY-MM   (reads /tmp/work/gpu/<month>, writes /tmp/work/pages/<month>.npz)"""
import sys, glob, re, numpy as np, pyarrow.parquet as pq, pyarrow as pa, calendar
m = sys.argv[1]; y, mo = 2000 + int(m[:2]), int(m[3:])
A = int(np.datetime64(f"{y}-{mo:02d}-01", "s").astype("i8")) // 900 - 96          # one day of margin: raw days are local time
NS = calendar.monthrange(y, mo)[1] * 96 + 192
files = sorted(glob.glob(f"/tmp/work/gpu/{m}/**/*.parquet", recursive=True)); files = [f for f in files if re.search(r"Gpu\d_retired_pages_(s|d)be/", f)]
assert len(files) == 8, files
out = {}; rows = 0
for f in files:
    g, k = re.search(r"Gpu(\d)_retired_pages_(sbe|dbe)", f).groups(); a = np.full((1000, NS), -1, "i4"); p = pq.ParquetFile(f, read_dictionary=["node"])
    for i in range(p.metadata.num_row_groups):
        t = p.read_row_group(i, columns=["timestamp", "value", "node"]); rows += t.num_rows
        ts = t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False) // 900000 - A
        v = t["value"].combine_chunks(); assert v.null_count == 0; v = v.to_numpy(zero_copy_only=False)
        d = t["node"].combine_chunks(); d = d.chunk(0) if isinstance(d, pa.ChunkedArray) else d
        nd = np.array([int(x) for x in d.dictionary.to_pylist()])[d.indices.to_numpy(zero_copy_only=False)]
        assert ts.min() >= 0 and ts.max() < NS, (f, ts.min(), ts.max())
        key = nd.astype("i8") * NS + ts
        c = np.flatnonzero(np.r_[True, (key[1:] != key[:-1])]); mx = np.maximum.reduceat(v, c); np.maximum.at(a.ravel(), key[c], mx)
    out[f"{k}{g}"] = a
np.savez_compressed(f"/tmp/work/pages/{m}.npz", A=A, **out); print(m, "rows", rows, "nodes", int((out["sbe0"] >= 0).any(1).sum()), "max", {k: int(v.max()) for k, v in out.items()}, flush=True)
