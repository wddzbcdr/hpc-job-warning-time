"""The alerts without a running job at release: what ran on the node in the hours around the counter rise."""
import sys; sys.path.insert(0, "/tmp/work/code")
from common import *
S = pd.read_parquet("/tmp/work/page_rises.parquet"); D = pd.read_parquet("/tmp/work/page_jobs.parquet")
J = {m: pd.read_parquet(f"/tmp/work/jobs_{m}.parquet") for m in ("22-04", "22-07", "22-08")}; J = pd.concat(J.values()).drop_duplicates(["job", "a", "e", "node"])
print(J.columns.tolist())
for i, x in S[D.run.values == 0].iterrows():
    c = (x.t + t0 + 1) * 900; q = J[(J.node == x.node) & (J.e > c - 6 * 3600) & (J.a < c + 3 * 3600)].sort_values("a")
    print(f"\nnode {x.node} rise in slot {x.utc} ({x.kind} gpu {x.gpu} {x.old}->{x.new}), event after {x.to_event} min; jobs {len(q)}")
    r = pd.DataFrame(dict(job=q.job, start=((q.a - c) / 60).round(1), end=((q.e - c) / 60).round(1), state=q.state.astype(str), nn=q.nn, user=q.user)); print(r.to_string() if len(r) < 40 else pd.concat([r.head(8), r.tail(30)]).to_string())
