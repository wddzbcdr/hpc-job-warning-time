"""Summit ClusterWise: read only the small columns (no hostname, no sensors) of the daily files by HTTP ranges; keep the rows with an XID or a label.
usage: summit_small.py PART NPART SECONDS"""
import sys, json, os, time, io, requests, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
part, npart = int(sys.argv[1]), int(sys.argv[2]); pa.set_cpu_count(1)
src = open("/tmp/work/code/summit_probe.py").read(); S = requests.Session(); exec(src[src.index("class R("):src.index('if __name__')])
F_ = sorted(json.load(open("/tmp/work/summit_tree.json")), key=lambda f: f["path"])[part::npart]; os.makedirs("/tmp/work/summit", exist_ok=True); C0 = ["timestamp", "job_begin_time", "job_end_time", "allocation_id"]
t1 = time.time()
for f in F_:
    o = "/tmp/work/summit/" + f["path"].replace("/", "_")
    if os.path.exists(o): continue
    if time.time() - t1 > float(sys.argv[3]): break
    h = R("https://huggingface.co/datasets/MachaParfait/ClusterWise/resolve/main/" + f["path"], f["size"]); p = pq.ParquetFile(h); C = [c for c in C0 if c in p.schema_arrow.names]; keep = []; tot = 0; busy = 0
    for g in range(p.metadata.num_row_groups):
        x = p.read_row_group(g, columns=["label", "xid"]); n = x.num_rows
        m = pc.or_(pc.fill_null(pc.not_equal(x["xid"], -1), True), pc.fill_null(pc.not_equal(x["label"], 0), True)); i = np.flatnonzero(m.to_numpy())
        t = p.read_row_group(g, columns=C); busy += (pc.sum(pc.not_equal(t["allocation_id"], 0)).as_py() or 0) if "allocation_id" in C else 0
        if len(i): d = t.take(i).to_pandas(); d["label"] = x["label"].take(i).to_numpy(); d["xid"] = x["xid"].take(i).to_numpy(); d["row"] = i + tot; d["rg"] = g; keep.append(d)
        tot += n
    k = pd.concat(keep) if keep else pd.DataFrame(columns=C + ["label", "xid", "row", "rg"]); k["rows_day"] = tot; k["busy_day"] = busy; k.to_parquet(o); print(f["path"], tot, busy, len(k), "MB", round(h.b / 1e6, 1), round(time.time() - t1), flush=True)
