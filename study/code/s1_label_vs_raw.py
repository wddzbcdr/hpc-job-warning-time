"""Priority 1a. Does the released 15-minute label equal the raw snapshot of the scheduler check at the start of its slot?
Raw: batchs::client::state, one record per node and snapshot. Released: observed/anomalous bits of the public cache (2021-01 on in the replay, all months stored)."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
R_ = []; 
for f in sorted(glob.glob("/tmp/work/nag/state_*.parquet")):
    d = pd.read_parquet(f); d = d[(d.node < 1000)]; d["r"] = row[d.node.values]; d = d[d.r >= 0]
    k = d.t.values // 900 - t0; ok = (k >= 0) & (k < T); d, k = d[ok], k[ok]; off = d.t.values % 900
    ob = obs[d.r.values, k]; an = anom[d.r.values, k]; rb = d.v.values > 0
    # the same comparison one slot earlier and later, to see that the alignment is sharp
    sh = {s: float((anom[d.r.values, np.clip(k + s, 0, T - 1)][(off == 0) & rb & obs[d.r.values, np.clip(k + s, 0, T - 1)]]).mean()) for s in (-1, 0, 1)}
    R_.append(dict(month=f[-13:-8], rows=len(d), on_quarter=float((off == 0).mean()), both=int(ob.sum()), differ=int((an != rb)[ob].sum()), raw_bad=int(rb.sum()), bad_same={s: round(v, 4) for s, v in sh.items()}))
D = pd.DataFrame(R_); print(D.to_string()); print("all months: compared", D.both.sum(), "differ", D.differ.sum(), "share", D.differ.sum() / D.both.sum())
json.dump(R_, open("/tmp/work/s1_label_vs_raw.json", "w"))
