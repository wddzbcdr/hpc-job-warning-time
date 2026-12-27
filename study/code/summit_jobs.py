"""Summit ClusterWise: what the job on the node does after an XID. Unit: first XID of a kind in an allocation. No exit state in the data, so 'ends soon after' is compared with a random moment of the same job."""
import glob, pandas as pd, numpy as np
D = []
for f in sorted(glob.glob("/tmp/work/summit/*.parquet")):
    d = pd.read_parquet(f); d["file"] = f[-16:-8]
    if len(d): D.append(d)
D = pd.concat(D, ignore_index=True); D["timestamp"] = pd.to_datetime(D.timestamp); days = D.file.nunique()
print("days", days, "rows", len(D), "no allocation", round((D.allocation_id == 0).mean(), 3), "label!=1", int((D.label != 1).sum()))
busy = D.drop_duplicates("file"); print("share of node-samples with a job", round(busy.busy_day.sum() / busy.rows_day.sum(), 3))
J = D[(D.allocation_id != 0) & D.job_begin_time.notna()].copy(); J["job_begin_time"] = pd.to_datetime(J.job_begin_time); J["job_end_time"] = pd.to_datetime(J.job_end_time)
n = J.groupby(["allocation_id", "xid", "timestamp"]).size().groupby(level=[0, 1]).max().rename("nodes")
g = J.sort_values("timestamp").groupby(["allocation_id", "xid"]).agg(t=("timestamp", "first"), last=("timestamp", "last"), a=("job_begin_time", "first"), e=("job_end_time", "first"), file=("file", "first")).join(n).reset_index()
g["left"] = (g.e - g.t).dt.total_seconds() / 60; g["dur"] = (g.e - g.a).dt.total_seconds() / 60; g["seen"] = (g["last"] - g.t).dt.total_seconds() / 60
g["p5"] = np.minimum(1, 5 / g.dur); g["hw"] = g.xid.isin([48, 61, 62, 63, 64, 74, 79, 92, 94, 95]); g["cross"] = g.e.dt.date != g.a.dt.date
r = g.groupby("xid").agg(allocs=("t", "size"), days=("file", "nunique"), node_max=("nodes", "max"), node_med=("nodes", "median"), ends_5min=("left", lambda v: (v <= 5).mean()), chance_5min=("p5", "mean"), runs_1h=("left", lambda v: (v > 60).mean()), left_med=("left", "median"), dur_med=("dur", "median"), neg=("left", lambda v: (v < 0).mean()), cross=("cross", "mean"), seen=("seen", "median"))
print(r.round(3).to_string()); h = g[g.hw]; print("hardware kinds: allocations", h.allocation_id.nunique(), "ends within 5 min", round((h.left <= 5).mean(), 3), "chance", round(h.p5.mean(), 3), "still running after 1 h", round((h.left > 60).mean(), 3)); h = g[~g.hw]; print("other kinds: allocations", h.allocation_id.nunique(), "ends within 5 min", round((h.left <= 5).mean(), 3), "chance", round(h.p5.mean(), 3), "after 1 h", round((h.left > 60).mean(), 3))
c = J[J.duplicated(["allocation_id", "xid"]) == False]; print("node-rows per first sample: XID nodes in jobs", int(g.nodes.sum()), "vs job-level events", len(g))
g.to_parquet("/tmp/work/summit_events.parquet")
