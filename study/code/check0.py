import sys; sys.path.insert(0, "/tmp/work/code")
from common import *
print(len(P), P.shared.sum(), P.k.nunique(), NODE_DAYS)
print(P.groupby("shared").k.nunique())
M = months(); print(M.dtypes, len(M))
a = ALERTS[(ALERTS.bud == 50)]
print(a.groupby(["set", "kind"]).size().unstack())
print(a.groupby(["set"]).t.nunique())
# rack check: do racks map to node//20 ?
print(np.bincount(nodes // 20))
