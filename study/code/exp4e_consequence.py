"""Experiment 4e: consequence of each node event for the jobs on the node (all jobs that overlap the last scorable slot before it, not only the longest)."""
import sys; sys.path.insert(0, "/tmp/work/code")
from common import *
z_ = np.load("/tmp/work/jobs.npz"); jn, ja, je, js = z_["node"], z_["a"], z_["e"], z_["s"]; first = np.searchsorted(jn, np.arange(1001))
def jobs(node, lo, hi):  # jobs of a node that end after lo and start before hi (sorted by end)
    s, f = first[node], first[node + 1]; i = s + np.searchsorted(je[s:f], lo, "right"); k = np.arange(i, f); return k[ja[k] < hi]
def outcome(node, c, on):
    k = jobs(node, on - 4500, on + 7200); a, e, s = ja[k], je[k], js[k]
    nf = ((s == 6) & (e <= on + 1800)).any(); ov = (a < c) & (e > c - 900); rel = (e - on) / 60
    cut = (ov & (np.abs(rel) <= 30) & np.isin(s, (2, 3, 4, 5))).any(); run = ov & (rel > 30)
    return nf, cut, run.any(), rel[ov].max() if ov.any() else np.nan
if __name__ == "__main__":
    Q = P[["r", "node", "k", "shared", "day"]].copy(); on = (Q.k.values + t0) * 900
    t = np.array([max(x for x in range(k - 1 - HI, k - LO) if x >= 0 and scor[r, x]) for r, k in zip(Q.r, Q.k)]); c = (t + t0 + 1) * 900
    Q[["nf", "cut", "run", "last"]] = [outcome(n, x, y) for n, x, y in zip(Q.node, c, on)]
    M = months(); M["r"] = row[M.node.values]; key = M.r.values.astype("i8") * T + M.k.values; u = lambda m: np.unique(key[m]); q = Q.r.values.astype("i8") * T + Q.k.values; cnt = lambda s: np.searchsorted(s, q + 24) - np.searchsorted(s, q)
    Q["brief"] = cnt(np.unique(key)) == 1; Q["hwa"] = cnt(u(M.hw.values)) > 0; Q["drain"] = cnt(u(M.dr.values)) > 0
    Q["cls"] = np.select([Q.nf.astype(bool), Q.cut.astype(bool), Q.run.astype(bool)], ["1 a job ended in NODE_FAIL", "2 a job ended FAILED/CANCELLED/OOM within 30 min", "3 jobs ran on >30 min past the onset"], "4 jobs had ended normally or earlier")
    Q["grp"] = np.select([Q.shared & Q.brief, Q.shared, Q.brief, Q.hwa], ["MW brief", "MW longer", "iso brief", "iso longer alarm"], "iso longer no alarm")
    print(WIN); print(pd.crosstab(Q.cls, Q.grp, margins=True).to_string()); i = Q[~Q.shared]
    print("share all", Q.cls.value_counts(normalize=True).round(3).to_dict()); print("share isolated", i.cls.value_counts(normalize=True).round(3).to_dict())
    r = i[i.cls.str.startswith("3")]; print("isolated, ran on: median further h", round(r["last"].median() / 60, 1), "drain flag 6 h", round(r.drain.mean(), 2), "brief", round(r.brief.mean(), 2)); r = r[~r.brief]; print("   longer ones: median h", round(r["last"].median() / 60, 1), "drain", round(r.drain.mean(), 2), "n", len(r))
    print("events with NODE_FAIL: onset slots", Q[Q.nf.astype(bool)].k.nunique(), "days", Q[Q.nf.astype(bool)].day.nunique(), "isolated", i[i.nf.astype(bool)].k.nunique(), i[i.nf.astype(bool)].day.nunique())
    rng = np.random.default_rng(0); tt = np.flatnonzero(test & scor.any(0)); R = []
    while len(R) < 6000:
        x, n = rng.choice(tt), rng.integers(0, N)
        if scor[n, x]: R.append(outcome(nodes[n], (x + t0 + 1) * 900, (x + t0 + 4) * 900))
    R = pd.DataFrame(R, columns=["nf", "cut", "run", "last"]).astype(float); cl = np.select([R.nf > 0, R.cut > 0, R.run > 0], ["1", "2", "3"], "4"); print("random busy node-slots, same rule:", pd.Series(cl).value_counts(normalize=True).round(3).sort_index().to_dict())
    Q.to_parquet(f"/tmp/work/consequence_{WIN}.parquet")
