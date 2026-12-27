"""Raw scheduler check as a matrix: node 0..999 x quarter-hour snapshot. 0 ok, 1..3 the raw state code, -1 no record. Second matrix: drain flag."""
import glob, json, numpy as np, pandas as pd
J = dict(t0=1762560 if False else None)
z = np.load("/tmp/pkg/repo/results/cache_main.npz"); T, t0 = int(z["T"]), int(z["t0"])
S = np.full((1000, T), -1, "i1"); D = np.zeros((1000, T), bool); off = 0
for f in sorted(glob.glob("/tmp/work/nag/state_*.parquet")):
    d = pd.read_parquet(f); d = d[(d.node >= 0) & (d.node < 1000)]; k = d.t.values // 900 - t0; ok = (k >= 0) & (k < T) & (d.t.values % 900 == 0); off += int((d.t.values % 900 != 0).sum()); d, k = d[ok], k[ok]
    S[d.node.values, k] = d.v.values; D[d.node.values, k] = d.dr.values
np.save("/tmp/work/raw_state.npy", S); np.save("/tmp/work/raw_drain.npy", np.packbits(D, axis=1)); print("records off the quarter left out", off, "nodes with records", int((S >= 0).any(1).sum()), "slots with records", int((S >= 0).any(0).sum()), "of", T, "codes", {int(a): int(b) for a, b in zip(*np.unique(S, return_counts=True))}, "drained", int(D.sum()))
