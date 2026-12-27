"""Addendum Y8: when does the power reading of a failing node stop to move, relative to the estimated loss S (last heartbeat)? The reading comes every 20 seconds from the service processor, on a channel of its own.
Stop: first reading after S - 30 min that begins at least ten minutes without a change of more than 20 W or without readings. Only traces that moved all the time from 90 to 30 minutes before S can tell (flat_before = 0). Control: the same node, S pretended 30 minutes earlier. usage: ab7_power_error.py OUT_DIR
The readings were cut out around the dates of the first version. Jobs whose date addendum AB corrected are left out."""
import sys, glob, numpy as np, pandas as pd
b = pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); out = []; G = np.arange(-100 * 3, 60 * 3)
for f in sorted(glob.glob('/tmp/work/p1_2*.parquet')):
    m = f[-13:-8].strip('_'); d = pd.read_parquet(f); d = d[d.kind == 'job']
    for u, x in d.groupby('uid'):
        S = x.S.iloc[0]
        if not abs(b.S[u] - S) < 1: continue          # addendum AB: this date was corrected after the readings had been cut out
        k = np.round((x.t.values - S) / 20).astype(int) - G[0]; p = np.full(len(G), np.nan); q = (k >= 0) & (k < len(G)); p[k[q]] = x.p.values[q]; r = dict(month=m, uid=u, inc=b.inc[u], have=np.isfinite(p[(G >= -90 * 3) & (G < 0)]).mean())
        fl = lambda a, z: any((lambda w: len(w) == 0 or w.max() - w.min() <= 20)(p[i:i + 30][np.isfinite(p[i:i + 30])]) for i in range(np.searchsorted(G, a), np.searchsorted(G, z)))
        r['flat_before'] = int(fl(-90 * 3, -40 * 3))
        for nm, s0 in (('loss', 0), ('control', -30 * 3)):
            v = np.nan
            for i in range(np.searchsorted(G, s0 - 30 * 3), np.searchsorted(G, s0 + (30 * 3 if nm == 'loss' else 0))):
                w = p[i:i + 30]; w = w[np.isfinite(w)]
                if len(w) == 0 or w.max() - w.min() <= 20: v = (G[i] - s0) / 3; break
            r[nm] = v; w = p[:np.searchsorted(G, s0 + 30 * 3)]
        j = np.flatnonzero(np.isfinite(p)); r['last_reading'] = G[j[-1]] / 3 if len(j) else np.nan; out.append(r)
D = pd.DataFrame(out); D.to_csv(sys.argv[1] + '/power_error.csv', index=False); ok = D[D.have > .8]; all_ = ok; ok = ok[ok.flat_before == 0]
print('traces', len(D), 'with power before the loss', len(all_), 'of them moving all the time before', len(ok), 'incidents', ok.groupby(['month', 'inc']).ngroups, '| share of traces without enough readings', round(1 - len(all_) / len(D), 3))
for nm in ('loss', 'control'):
    v = ok[nm]; g = ok.assign(v=v).dropna(subset=['v']); I = g.groupby(['month', 'inc']).v.median(); print(nm, 'power stops moving within 30 min of S in', round(v.notna().mean(), 3), 'of the traces; minutes after S, quantiles 1 5 25 50 75 95 99:', v.quantile([.01, .05, .25, .5, .75, .95, .99]).round(1).tolist(), '| incidents', len(I), 'median', round(I.median(), 2), 'quantiles 5 25 75 95', I.quantile([.05, .25, .75, .95]).round(1).tolist(), '| within 1, 2, 5 min', [round((v.abs() <= x).sum() / len(ok), 3) for x in (1, 2, 5)], '| more than 1, 5 min before S', [round((v < -x).sum() / len(ok), 3) for x in (1, 5)], 'after S', [round((v > x).sum() / len(ok), 3) for x in (1, 5)])
