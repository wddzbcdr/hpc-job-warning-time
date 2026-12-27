"""Addendum X, step 2: exhausted memory, trees that see only changes of a job on a node, rank of the failing node among busy nodes. usage: aa2_os_analysis.py READINGS_DIR OUT_DIR [stages, default states,15-90,5-15,0-5,who]
The stages can run as separate processes; "0-5" also computes how the last-minutes model does at longer leads."""
import sys, glob, os; sys.path.insert(0, '/mnt/project-files/paper2/code'); import numpy as np, pandas as pd, z_when as Z; from z_when import *
I, O = sys.argv[1], sys.argv[2]; STAGES = sys.argv[3].split(',') if len(sys.argv) > 3 else ['states', '15-90', '5-15', '0-5', 'who']; os.makedirs(O, exist_ok=True); rng = np.random.default_rng(0); SER = ['avail', 'swap', 'load', 'idle', 'wio', 'system', 'procs', 'net']
A = pd.read_parquet('/tmp/work/when_m100/m_pairs.parquet').set_index('pid', drop=False); f = sorted(glob.glob(I + '/*_win.npz')); z = [np.load(x) for x in f]; pid = np.concatenate([x['pid'] for x in z]); D = np.concatenate([x['D'] for x in z]).astype('f4')
A = A.loc[pid].reset_index(drop=True); case = (A.kind == 'loss').values; have = np.isfinite(D[:, 0, 118:]).sum(1) >= 30; print('months', len(f), 'pairs', len(A), 'with readings in the last 90 minutes', have.sum(), '| losses', (case & have).sum(), 'incidents', A.inc[case & have].nunique(), 'of', A.inc[case].nunique())


def boot(v, n=4000):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (n, len(v)))].mean(1); return [v.mean(), *np.quantile(b, [.025, .975])]


# 1. exhausted memory (and the other simple states), share of incidents
rows = []; M = D[:, :, 88:]                                                          # minute S-120 ... S
STATE = {'memory < 5%': (0, '<', .05), 'memory < 27.1%': (0, '<', .271), 'memory < 55.8%': (0, '<', .558), 'swap > 50%': (1, '>', .5), 'load > 256': (2, '>', 2.), 'system > 50%': (5, '>', .5), 'wait > 25%': (4, '>', .25)}
with np.errstate(invalid='ignore'):
    for n, (j, o, q) in STATE.items() if 'states' in STAGES else ():
        c = (M[:, j] < q) if o == '<' else (M[:, j] > q); c3 = c.copy(); c3[:, 2:] = c[:, 2:] & c[:, 1:-1] & c[:, :-2]; c3[:, :2] = False
        base = D[:, j, :84]; old = ((base < q) if o == '<' else (base > q)).any(1)      # 15-minute means, 24 to 3 hours before
        for w, (a, b) in {'15-90': (30, 105), '0-15': (106, 120)}.items():
            hit = c3[:, a:b + 1].any(1)
            for tag, h in (('any', hit), ('new', hit & ~old)):
                x = pd.DataFrame(dict(inc=A.inc[have], case=case[have], h=h[have])); g = x[x.case].groupby('inc').h.agg(['mean', 'any']); r = x[~x.case].groupby('inc').h.mean()
                m, lo, hi = boot(g['mean']); rows.append(dict(state=n, window=w, kind=tag, incidents=len(g), any=int(g['any'].sum()), share=m, lo=lo, hi=hi, same_age=r.reindex(g.index).mean()))
if rows: R = pd.DataFrame(rows); R.to_csv(O + '/states.csv', index=False); print(R.round(3).to_string())

# 2. trees that see only changes relative to the pair's own past
B = D[:, :, :88].transpose(0, 2, 1); tail = M[:, :, 1:].reshape(len(M), 8, 8, 15); k = np.isfinite(tail); T15 = np.where(k.sum(3) >= 5, np.where(k, tail, 0).sum(3) / np.maximum(k.sum(3), 1), np.nan).transpose(0, 2, 1)
five = lambda lead: (lambda x: np.where(np.isfinite(x).sum(2) >= 2, np.where(np.isfinite(x), x, 0).sum(2) / np.maximum(np.isfinite(x).sum(2), 1), np.nan))(M[:, :, 120 - lead - 4:121 - lead])
ten = (lambda x: np.where(np.isfinite(x).sum(2) >= 4, np.where(np.isfinite(x), x, 0).sum(2) / np.maximum(np.isfinite(x).sum(2), 1), np.nan))(M[:, :, 106:116])
x15 = 1440 - 15 * np.arange(1, 97); floor = None; K = len(A); A['pid'] = np.arange(K); A['seg'] = A.pid


def rowset(extra, lead):
    """15-minute means from 24 hours before the loss, up to the last one that ends before the window, then the window's own row"""
    S0 = np.concatenate([B, T15], 1); keep = x15 >= (15 if extra is None else max(lead + 5, 15)); X = S0[:, keep]; x = x15[keep]
    if extra is not None: X = np.concatenate([X, extra[:, None]], 1); x = np.r_[x, lead]
    n = X.shape[1]; t = (A.S.values[:, None] - 60. * x[None]).ravel(); return X.reshape(-1, 8).astype('f4'), t, np.arange(K) * n, (np.arange(K) + 1) * n


sd = np.array([np.nanmedian(np.nanstd(B[::50, :, c], 1)) for c in range(8)]); FL = .25 * np.where(np.isfinite(sd) & (sd > 0), sd, np.nanmax(np.r_[1e-3, sd[sd > 0].min() if (sd > 0).any() else 1e-3])); print('floors', FL.round(4).tolist())
out, scores = [], {}; ok = have & np.isfinite(B[:, :, 0]).sum(1).__ge__(8)
for name, extra, lead, h in (('15-90', None, 15, (15, 90)), ('5-15', ten, 5, (4.9, 5.1)), ('0-5', five(0), 0, (-.1, .1))):
    if name not in STAGES: continue
    X, t, st, en = rowset(extra, lead); F = changes(X, t, st, en, FL.astype('f8'), np.array([1, 2, 4]), np.array([2100., 3900., 7500.])); Z.H0, Z.H1 = h
    Q = A[ok].reset_index(drop=True); W = Z.table(Q, A.pid.values, st, en, t, code=lambda q: q.pid.values); m = Q.set_index('pid'); W['part'] = m.part.reindex(W.pid).values.astype(int); L = []; models = {}
    for s in (0, 1, 2):
        q = np.full(len(W), np.nan)
        for b in sorted(W.part.unique()):
            k = (W.part == b).values; V = weights(W[~k], Q, s); g = tree(F, V, s); q[k] = g.predict_proba(F[W.row.values[k]])[:, 1]; models[s, b] = g
        L.append(compare(when(W, q), Q))
    o, g = summary(L, rng); o.update(window=name); out.append(o); print(o, flush=True); g.to_csv(f'{O}/when_{name}.csv')
    if name == '0-5': scores = models
for o in out: pd.DataFrame([o]).to_csv(f"{O}/when_{o['window']}_summary.csv", index=False)

# 3. the model of the last five minutes, applied some minutes earlier: share of incidents above the level that 1% of the same-age jobs reach
det = []
for lead in (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 45, 60, 75, 90) if scores else ():
    X, t, st, en = rowset(five(lead), lead); F = changes(X, t, st, en, FL.astype('f8'), np.array([1, 2, 4]), np.array([2100., 3900., 7500.])); last = F[en - 1]
    for s in (0, 1, 2):
        q = np.full(K, np.nan)
        for b in sorted(A.part.unique()):
            k = (A.part == b).values & ok
            if (s, b) in scores and k.any(): q[k] = scores[s, b].predict_proba(last[k])[:, 1]
        for fa in (.01, .001):
            th = np.nanquantile(q[~case & ok], 1 - fa); g = pd.Series(q[case & ok] > th).groupby(A.inc[case & ok].values).mean(); det.append(dict(lead=lead, seed=s, false=fa, incidents=len(g), share=g.mean(), any=int((g > 0).sum()), lo=boot(g)[1], hi=boot(g)[2]))
if det: d = pd.DataFrame(det); d.to_csv(O + '/lead.csv', index=False); print(d.groupby(['false', 'lead'])[['incidents', 'share', 'lo', 'hi']].mean().round(3).to_string())

# 4. which job: rank of the failing node among the other busy nodes at the same time
if 'who' not in STAGES: sys.exit()
r = pd.concat([pd.read_parquet(x) for x in sorted(glob.glob(I + '/*_rank.parquet'))]); r['band'] = r.lead.map(lambda x: '2-10' if x <= 10 else '15-90' if x <= 90 else f'{x // 60} h'); wh = []
for band, g in r.groupby('band'):
    for n in SER:
        v = g.dropna(subset=['r_' + n]).groupby(['inc', 'id'])['r_' + n].mean().groupby('inc').mean()
        if len(v): m, lo, hi = boot(1 - v if n == 'avail' else v); wh.append(dict(band=band, series=n, incidents=len(v), auroc=m, lo=lo, hi=hi))
w = pd.DataFrame(wh); w.to_csv(O + '/who.csv', index=False); print(w.pivot(index='series', columns='band', values='auroc').round(3).to_string()); print(w[w.series.isin(['avail', 'load'])].round(3).to_string())
