import sys, glob; sys.path.insert(0, "/tmp/work/code")
from common import *
o = []
for f in sorted(glob.glob("/tmp/work/jobs_*.parquet")):
    d = pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn"]); d = d[row[d.node.values] >= 0]; d["state"] = pd.Categorical(d.state.astype(str), ["COMPLETED", "TIMEOUT", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "PREEMPTED", "NODE_FAIL"]).codes.astype("i1"); o.append(d)
d = pd.concat(o, ignore_index=True).drop_duplicates(["job", "a", "e", "node"]).sort_values(["node", "e"]); np.savez("/tmp/work/jobs.npz", job=d.job.values, node=d.node.values.astype("i2"), a=d.a.values, e=d.e.values, s=d.state.values, nn=d.nn.values.astype("i2")); print(len(d), d.state.value_counts().to_dict())
