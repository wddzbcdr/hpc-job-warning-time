"""Addendum Y6: saved minus spent with whole weeks resampled together, for every candidate of the selection and for every later deployment;
and the choice that follows if test 2 asks for a positive lower limit of this difference instead of the gamma limit.
usage: ac3_net_bootstrap.py mira|theta|intrepid|stampede|m100 TABLES CHOICES_DIR OUT_DIR"""
import contextlib, io, sys, numpy as np, pandas as pd; SYS, T, C, O = sys.argv[1:5]; EX = __import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/../toolkit/examples/'; WEEK = 7 * 86400.; R = 4000; rng = np.random.default_rng(0)
def load(name, args, stop):
    s = open(EX + name).read(); i = s.index(stop); g = {'__name__': 'part', '__file__': EX + name}; sys.argv = [name] + args
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(s[:i], name, 'exec'), g)
    return g
def weekly(aj, losses, start, stop, g, interval):
    """node-hours saved and spent by week"""
    jc = g['jc']; n = int(np.ceil((stop - start) / WEEK)); s, c = np.zeros(n), np.zeros(n); W = g['W']; ck = g['CHECKPOINT']
    if len(aj):
        k = jc.core._one_per_job(aj, W); m = k.nodes.values.astype(float); np.add.at(c, np.clip(((k.t.values - start) // WEEK).astype(int), 0, n - 1), np.asarray(ck(m), float) / 60 * m); _, sp, v = jc.bill(aj, losses, ck, interval, W); assert abs(sp - c.sum()) < 1e-6 * max(sp, 1); at = losses.groupby('inc').S.min().reindex(v.index).values; np.add.at(s, np.clip(((at - start) // WEEK).astype(int), 0, n - 1), v.values)
    return s, c
def limits(d, width):
    """one-sided 95% lower limit and two-sided 95% interval of the sum, blocks of `width` weeks resampled"""
    n = len(d); k = int(np.ceil(n / width)); cs = np.r_[0, np.cumsum(np.r_[d, d[:width]])]; b = np.zeros(R)
    for i in range(k): x = rng.integers(0, n, R); w = min(width, n - i * width); b += cs[x + w] - cs[x]
    return np.quantile(b, [.05, .025, .975])
def row(aj, losses, start, stop, g, interval):
    s, c = weekly(aj, losses, start, stop, g, interval); a, b = limits(s - c, 1), limits(s - c, 4); return dict(weeks=len(s), weeks_with_savings=int((s > 0).sum()), saved=s.sum(), spent=c.sum(), net=(s - c).sum(), low_1w=a[0], lo95_1w=a[1], hi95_1w=a[2], low_4w=b[0], lo95_4w=b[1], hi95_4w=b[2])
sel, late, ch = [], [], []
def choices(key, cands, table, ks):
    """table: score table of the choice; cands: rows of this script"""
    t = table.loc[ks]; g1 = t[(t.hits > 0) & (t.p < .05 / len(ks))]; q = pd.DataFrame(cands).set_index('cand').loc[ks]
    for nm, ok in (('gamma limit', t.saved_low > t.spent), ('weeks', q.low_1w > 0), ('blocks of four weeks', q.low_4w > 0)):
        x = g1[ok.reindex(g1.index)]; ch.append(dict(**key, gate=nm, candidates=len(ks), pass_test1=len(g1), pass_gate2=int(ok.sum()), pick=x.sort_values(['hits', 'notifications'], ascending=[False, True]).index[0] if len(x) else 'none'))
if SYS in ('mira', 'theta', 'intrepid'):
    g = load('alcf.py', [SYS, T, O], 'def outcome'); tb = g['table']; r = [dict(cand=k, **row(g['on_jobs'](x), g['first'], g['t0'], g['cut'], g, g['INTERVAL'])) for k, x in g['seen'].items()]; sel += r
    for b in g['BUDGETS']: ks = [k for k in g['seen'] if g['rate'][k] <= b]; choices(dict(system=SYS, budget=b), r, tb, ks)
    D = pd.read_csv(f'{C}/{SYS}_choice.csv'); D = D[D.pick != 'none']
    for (s, k), x in D.groupby(['standard', 'pick']): late.append(dict(standard=s, budgets=' '.join(f'{b:g}' for b in x.budget), pick=k, **row(g['on_jobs'](g['later'][k]), g['last'], g['cut'], g['t1'], g, g['INTERVAL'])))
elif SYS == 'stampede':
    g = load('stampede.py', [T, O], 'rows, scores = [], []'); A, sc = g['A'], pd.read_csv(f'{C}/stampede_scores.csv')
    for (s, b), x in A[A.part == 'cand'].groupby(['seed', 'budget']): r = [dict(seed=s, budget=b, cand=k, **row(y[['t', 'job', 'nodes']], g['lost_first'], g['start'], g['cut'], g, g['INTERVAL'])) for k, y in x.groupby('model')]; sel += r; choices(dict(system=SYS, seed=s, budget=b), r, sc[(sc.seed == s) & (sc.budget == b)].set_index('name'), [q['cand'] for q in r])
    D = pd.read_csv(f'{C}/stampede_choice.csv'); D = D[D.pick != 'none']
    for d in D.itertuples(): x = A[(A.part == 'later') & (A.seed == d.seed) & (A.budget == d.budget) & (A.model == d.pick)]; late.append(dict(standard=d.standard, seed=d.seed, budgets=f'{d.budget:g}', pick=d.pick, **row(x[['t', 'job', 'nodes']], g['lost_last'], g['cut'], g['t1'], g, g['INTERVAL'])))
else:
    slots = pd.read_parquet(f'{T}/marconi100_slots.parquet')                                  # addendum AE: 15-minute slots with data
    for tag in ('seed0', 'seed1', 'seed2'):
        g = load('m100.py', [T, O, tag], 'rows, cache = [], {}'); bl, lost, A = g['blocks'], g['lost'], g['A']; sc = pd.read_csv(f'{C}/m100_scores_{tag}_partner.csv')
        for f in g['FOLDS']:
            now = lost[lost.block.isin(range(152, f))]
            for b in g['BUDGETS']: r = [dict(seed=tag, block=f, budget=b, cand=m, **row(g['on_jobs'](g['history'](f, b, m)), now, bl.start[152], bl.start[f], g, g['INTERVAL'][f])) for m in 'ABC']; sel += r; choices(dict(system=SYS, seed=tag, block=f, budget=b), r, sc[(sc.fold == f) & (sc.budget == b)].set_index('name'), list('ABC'))
        D = pd.read_csv(f'{C}/m100_choice_{tag}_partner.csv'); D = D[D.pick != 'none']
        for b, x in list(D[D.standard == 'events'].groupby('budget')):                      # one deployment over all blocks per budget
            s, c = [], []
            for d in x.itertuples(): y = A[(A['set'] == d.pick) & (A.budget == b) & (A.fold == d.fold) & (A.part == 't')]; s_, c_ = weekly(g['on_jobs'](y), lost[lost.block == d.fold], bl.start[d.fold], bl.stop[d.fold], g, g['INTERVAL'][d.fold]); s.append(s_); c.append(c_)
            s, c = np.concatenate(s), np.concatenate(c); l1, l4 = limits(s - c, 1), limits(s - c, 4); late.append(dict(standard='events', seed=tag, budgets=f'{b:g}', pick=' '.join(f'{d.fold}{d.pick}' for d in x.itertuples()), weeks=len(s), weeks_with_data=sum(((slots.t[slots.block == d.fold] - bl.start[d.fold]) // WEEK).nunique() for d in x.itertuples()), weeks_with_savings=int((s > 0).sum()), saved=s.sum(), spent=c.sum(), net=(s - c).sum(), low_1w=l1[0], lo95_1w=l1[1], hi95_1w=l1[2], low_4w=l4[0], lo95_4w=l4[1], hi95_4w=l4[2]))
S, L, H = pd.DataFrame(sel), pd.DataFrame(late), pd.DataFrame(ch); S.to_csv(f'{O}/net_selection_{SYS}.csv', index=False); L.to_csv(f'{O}/net_later_{SYS}.csv', index=False); H.to_csv(f'{O}/net_choice_{SYS}.csv', index=False)
print(SYS, 'candidate sets with a positive lower limit, weeks and four weeks:', int((S.low_1w > 0).sum()), int((S.low_4w > 0).sum()), 'of', len(S)); print(H.assign(dep=H.pick != 'none').groupby('gate', sort=False)[['pass_test1', 'pass_gate2', 'dep']].sum().to_string()); print(L.round(1).to_string() if len(L) else 'nothing deployed later')
