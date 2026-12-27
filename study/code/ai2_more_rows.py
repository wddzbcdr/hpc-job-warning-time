"""Addendum AB: features of the slots that are needed for the corrected loss times and were not stored before (as in b8_rows.py).
usage (from /tmp/replay): ai2_more_rows.py WANT.parquet OUT.npz RACK..."""
import sys; sys.path.insert(0, 'scripts'); from replay_lib import *
W = pd.read_parquet(sys.argv[1]).drop_duplicates(); D = {int(n): np.sort(x.t.values) for n, x in W.groupby('n')}; O = []
for r in sys.argv[3:]:
    for n, raw in nodes(r):
        if n not in D: continue
        X, y, o, bad, ev, el, fo = load(n, raw); w = D[n]; k = w[el[w]]; print('node', n, 'slots wanted', len(w), 'on which a warning is possible', len(k), flush=True)
        if len(k): A, B = feats(X, o, bad, k); O.append((np.full(len(k), n, 'i2'), k.astype('i4'), A, B))
if O: np.savez(sys.argv[2], n=np.concatenate([a[0] for a in O]), t=np.concatenate([a[1] for a in O]), A=np.concatenate([a[2] for a in O]), B=np.concatenate([a[3] for a in O]))
