import sys, json; sys.path.insert(0, "/tmp/work/code")
from exp1_units import *
for s in "ABC":
    d = ALERTS[(ALERTS.set == s) & (ALERTS.bud == 50)].sort_values(["r", "t"])
    h = hits_of(d.r.values.astype(int), d.t.values.astype(int))
    q = P.iloc[h]; tot = P.groupby("k").size()
    g = q.groupby("k").agg(hits=("node", "size"), racks=("rack", "nunique"), shared=("shared", "first"), utc=("utc", "first")); g["n"] = tot[g.index]
    al = [int(((d.t >= k - 7) & (d.t <= k - 3)).sum()) for k in g.index]; g["alerts_30_90_before"] = al
    free = [int(scor[:, k - 7:k - 2].any(1).sum()) for k in g.index]; g["nodes_that_could_alert"] = free
    print(s); print(g.to_string())
