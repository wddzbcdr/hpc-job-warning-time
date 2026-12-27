"""System metrics of one raw month at 15 minutes: last reading per node and slot. usage: sys_slots.py YY-MM metric [metric ...]"""
import sys, glob, numpy as np, pyarrow.parquet as pq, pyarrow as pa, calendar
m = sys.argv[1]; y, mo = 2000 + int(m[:2]), int(m[3:]); A = int(np.datetime64(f"{y}-{mo:02d}-01", "s").astype("i8")) // 900 - 96; NS = calendar.monthrange(y, mo)[1] * 96 + 192
for k in sys.argv[2:]:
    f = glob.glob(f"/tmp/work/gpu/{m}/**/metric={k}/a_0.parquet", recursive=True)[0]; a = np.full((1000, NS), np.nan, "f8" if k == "boottime" else "f4"); p = pq.ParquetFile(f, read_dictionary=["node"]); rows = 0
    for i in range(p.metadata.num_row_groups):
        t = p.read_row_group(i, columns=["timestamp", "value", "node"]); rows += t.num_rows; ts = t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False) // 900000 - A; v = np.asarray(t["value"].combine_chunks().to_numpy(zero_copy_only=False), "f8")
        d = t["node"].combine_chunks(); d = d.chunk(0) if isinstance(d, pa.ChunkedArray) else d; nm = d.dictionary.to_pylist(); lut = np.array([int(x) if str(x).isdigit() and int(x) < 1000 else -1 for x in nm]); nd = lut[d.indices.to_numpy(zero_copy_only=False)]; ok = (nd >= 0) & (ts >= 0) & (ts < NS); ts, v, nd = ts[ok], v[ok], nd[ok]
        key = nd.astype("i8") * NS + ts; c = np.flatnonzero(np.r_[key[1:] != key[:-1], True]); a.ravel()[key[c]] = v[c]
    np.save(f"/tmp/work/pages/{k}_{m}.npy", a); print(m, k, "rows", rows, "nodes", int(np.isfinite(a).any(1).sum()), "quantiles", np.nanpercentile(a, [0, 1, 50, 99, 100]).round(2).tolist(), flush=True)
