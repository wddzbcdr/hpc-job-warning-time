"""Shared loading for the second-paper exploration. Reads only the released cache and alert table of hpc-label-audit (commit 254e26b)."""
import numpy as np, pandas as pd, glob
R = "/tmp/pkg/repo/results/"
z = np.load(R + "cache_main.npz", allow_pickle=False)
T, t0 = int(z["T"]), int(z["t0"])
nodes = z["nodes"].astype(int)
N = len(nodes)
bits = lambda k: np.unpackbits(z[k], axis=1)[:, :T].astype(bool)
scor, obs, anom = bits("scorable"), bits("observed"), bits("anomalous")
block = z["block"].astype(int)
shared = np.unpackbits(z["shared"])[:T].astype(bool)
FOLDS = np.arange(153, 159)
test = np.isin(block, FOLDS)
events = z["events"].astype(int)
row = np.full(1000, -1); row[nodes] = np.arange(N)
week = ((t0 + np.arange(T)) // 96 + 3) // 7
import os
WIN = os.environ.get("WIN", "main")
LO, HI = {"main": (2, 6), "short": (1, 5), "long": (4, 8)}[WIN]
SIL = 4
EV = np.zeros((N, T), bool)
e = events[row[events[:, 0]] >= 0]
EV[row[e[:, 0]], e[:, 1]] = True
pool = [(row[n], k) for n, k, s in events if row[n] >= 0 and k > HI + 1 and test[k - LO - 1] and scor[row[n], k - 1 - HI:k - LO].any()]
P = pd.DataFrame(pool, columns=["r", "k"])
P["node"] = nodes[P.r]; P["shared"] = shared[P.k]; P["week"] = week[P.k]; P["rack"] = P.node // 20
P["utc"] = pd.to_datetime((P.k + t0) * 900, unit="s", utc=True)
P["day"] = P.utc.dt.strftime("%Y-%m-%d")
assert len(P) == {"main": 4900, "short": 4733, "long": 5401}[WIN], len(P)
NODE_DAYS = scor[:, test].sum() / 96
ALERTS = pd.read_parquet(R + f"alerts_{WIN}.parquet")
ALERTS["r"] = row[ALERTS.node.values]
def months():
    M = pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(R + "months/??-??.parquet"))])
    M["k"] = M.ts.astype("int64") // 900 - t0
    return M
