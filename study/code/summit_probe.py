"""Fields, row groups and label rows of one ClusterWise day, read by HTTP ranges (no full download)."""
import json, io, sys, time, requests, pyarrow.parquet as pq, pandas as pd
S = requests.Session(); L = []; u = "https://huggingface.co/api/datasets/MachaParfait/ClusterWise/tree/main?recursive=true&limit=1000"
while u:
    r = S.get(u, timeout=60); L += r.json(); u = r.links.get("next", {}).get("url")
F_ = [f for f in L if f["path"].endswith(".parquet")]; json.dump(F_, open("/tmp/work/summit_tree.json", "w"))
print("files", len(F_), "GB", round(sum(f["size"] for f in F_) / 1e9, 1), pd.Series([f["path"].split("/")[0] for f in F_]).value_counts().sort_index().to_dict(), "other", [f["path"] for f in L if f["type"] == "file" and not f["path"].endswith(".parquet")])
print(S.get("https://huggingface.co/api/datasets/MachaParfait/ClusterWise", timeout=60).json().get("sha"))
class R(io.RawIOBase):
    def __init__(s, u, n): s.u, s.n, s.p, s.b = u, n, 0, 0
    def readable(s): return True
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0): s.p = o if w == 0 else s.p + o if w == 1 else s.n + o; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else min(k, s.n - s.p)
        if k <= 0: return b""
        for i in range(5):
            r = S.get(s.u, headers={"Range": f"bytes={s.p}-{s.p + k - 1}"}, timeout=60)
            if r.status_code == 206 and len(r.content) == k: s.p += k; s.b += k; return r.content
            time.sleep(1 + i)
        raise IOError(r.status_code)
if __name__ == "__main__":
    f = [x for x in F_ if "20200106" in x["path"]][0]; h = R("https://huggingface.co/datasets/MachaParfait/ClusterWise/resolve/main/" + f["path"], f["size"]); p = pq.ParquetFile(h); md = p.metadata
    print(f["path"], md.num_rows, md.num_row_groups); print([(c.name, str(c.type)) for c in p.schema_arrow])
    small = ["timestamp", "node_state", "hostname", "job_begin_time", "job_end_time", "allocation_id", "label", "xid"]; ix = {md.row_group(0).column(i).path_in_schema: i for i in range(md.num_columns)}
    print({c: round(sum(md.row_group(r).column(ix[c]).total_compressed_size for r in range(md.num_row_groups)) / 1e6, 2) for c in ix if c in small})
    t = p.read_row_group(0, columns=small).to_pandas(); print(t.head(3).to_string()); print(t.node_state.value_counts(dropna=False).head()); print("no job", t.allocation_id.isna().mean(), "bytes read MB", h.b / 1e6)
