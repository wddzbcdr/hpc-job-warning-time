"""Exact time of each counter rise from the raw 20-second readings: last reading with the old value, first with the new one, against the ends of the jobs on the node."""
import sys, glob; sys.path.insert(0, "/tmp/work/code")
from common import *
import pyarrow.parquet as pq, pyarrow as pa, pyarrow.compute as pc
S = pd.read_parquet("/tmp/work/page_rises.parquet"); O = []
for i, x in S.iterrows():
    k, g = x.kind.split("+")[0], x.gpu.split("+")[0]; f = glob.glob(f"/tmp/work/gpu/{x.month}/**/metric=Gpu{g}_retired_pages_{k}/a_0.parquet", recursive=True)[0]; p = pq.ParquetFile(f); c = (x.t + t0) * 900; R = []
    for i_ in range(p.metadata.num_row_groups):
        s = p.metadata.row_group(i_).column(0).statistics; a, b = s.min.timestamp(), s.max.timestamp()
        if b < c - 3600 or a > c + 900: continue
        t = p.read_row_group(i_); m = pc.equal(t["node"], str(x.node)); t = t.filter(m)
        if t.num_rows: R.append(pd.DataFrame(dict(ts=t["timestamp"].cast(pa.int64()).to_numpy() / 1000, v=t["value"].to_numpy())))
    R = pd.concat(R).sort_values("ts"); R = R[(R.ts > c - 3600) & (R.ts < c + 900)]; up = R[(R.v >= x.new) & (R.ts >= c)]; lo = R[(R.v <= x.old) & (R.ts < up.ts.min())]
    O.append(dict(node=x.node, kind=x.kind, slot=x.utc, close=c + 900, last_old=lo.ts.max() if len(lo) else np.nan, first_new=up.ts.min()))
O = pd.DataFrame(O); O.to_parquet("/tmp/work/page_exact.parquet"); O["gap_s"] = O.first_new - O.last_old; O["before_release_min"] = (O.close - O.first_new) / 60
print(O[["node", "kind", "slot", "gap_s", "before_release_min"]].round(1).to_string())
J = pd.concat([pd.read_parquet(f"/tmp/work/jobs_{m}.parquet") for m in ("22-04", "22-07")]).drop_duplicates(["job", "a", "e", "node"])
for i, x in O[O.kind.str.contains("dbe")].iterrows():
    q = J[(J.node == x.node) & (J.e > x.first_new - 3600) & (J.a < x.first_new + 600)].sort_values("a"); print("\nnode", x.node, "rise read at", pd.to_datetime(x.first_new, unit="s"), "last old reading", round(x.first_new - x.last_old), "s before")
    print(pd.DataFrame(dict(start_s=(q.a - x.first_new).round(), end_s=(q.e - x.first_new).round(), state=q.state.astype(str), nn=q.nn, user=q.user)).to_string())
