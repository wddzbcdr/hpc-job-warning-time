"""Addendum Y4: how often does each standard deploy a predictor whose warnings fall on random eligible units? And do the real candidates and the deployed ones do better than that?
usage: ab5_replay.py FAMILY OCC_DIR OUT_DIR REPLAYS free|rack    FAMILY: mira theta intrepid (rules), mira_models theta_models, stampede, m100_seed0 m100_seed1 m100_seed2"""
import sys, json, glob, time; sys.path.insert(0, '/mnt/project-files/paper2/code'); from replay_engine import *
FAM, OCC, O, R, MODE = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]; mode = dict(free=1, rack=2)[MODE]; SYS = FAM.split('_')[0]; T0 = time.time(); T = '/mnt/project-files/paper2/data/tables/'; W = jc.Window(); B = (.1, .25, .5, 1, 2, 5); DAY = 86400.; rd = lambda n: pd.read_parquet(T + n + '.parquet'); D = '/tmp/work/'; say = lambda *x: print(*x, round(time.time() - T0), flush=True)
G = []           # one entry per choice: name, candidates {name: (t, unit, batch)}, function that sets the losses, number of units of the Poisson test, tables for jc.score
def score(c, units, first, bill, cost, interval, ev, evw):
    t = {}
    for k, g in c.items():
        r = jc.evidence(g, first, units, W, g.loc[g.job >= 0, ['t', 'job', 'nodes']]); h, p = jc.caught(g, ev, units, evw, need_job=False) if ev is not None else (np.zeros(1), np.zeros(1)); _, sp, v = jc.bill(g.loc[g.job >= 0, ['t', 'job', 'nodes']], bill, cost, interval, W); t[k] = dict(hits=r['hits'], lam=r['expected'], p=r['p'], ev=int(h.sum()), lam_ev=p.sum(), spent=sp, saved=v.sum())
    return pd.DataFrame(t).T
later = []       # deployed candidates in the later period
if FAM in ('mira', 'theta', 'intrepid'):
    E = Replay(f'{OCC}/occ_{SYS}.npz', SYS); m = json.load(open(T + SYS + '_meta.json')); t0, t1, cut, N = m['t0'], m['t1'], m['cut'], int(m['n_units']); L = rd(SYS + '_losses').sort_values('S', ignore_index=True); L['inc'] = jc.incidents(L.S.values); jobs = rd(SYS + '_jobs'); IV = systems.interval(jobs, L, cut, E.cost, t0); ev = rd(SYS + '_events').rename(columns={'t': 'S'}).assign(a=np.nan); ev = ev[(ev.S >= t0) & (ev.S < t1)]; A = {k: g for k, g in rd(SYS + '_alerts').groupby('rule')}
    seen = {k: g[(g.t >= t0) & (g.t < cut)] for k, g in A.items()}; rate = {k: jc.notifications(g.t.values, W) / ((cut - t0) / DAY) for k, g in seen.items()}; seen = {k: g for k, g in seen.items() if len(g) and rate[k] <= 5}; first, last = L[(L.S >= t0) & (L.S < cut)], L[(L.S >= cut) & (L.S < t1)]; EV1, EV2 = ev[ev.S < cut], ev[ev.S >= cut]; used = np.flatnonzero(np.diff(E.ptr) > 0); all_u = np.flatnonzero(np.isin(E.holder, used)).astype('i4'); say(FAM, 'units that ever had a job', len(all_u), 'of', N, 'interval', IV / 60)
    tab = score(seen, N, first, first, E.cost, IV, EV1, W); pool = lambda b: (all_u, np.zeros(b.max() + 1, 'i8'), np.full(b.max() + 1, len(all_u))); code = lambda g: (g.t.values // 60).astype('i8') - int(t0 // 60); G = [(f'{b:g}', [k for k in seen if rate[k] <= b]) for b in B]; SETS = {'': (seen, first, first, IV, EV1, W, tab)}
    C = pd.read_csv(f'/mnt/project-files/paper2/results/final3/{SYS}_choice.csv'); C = C[C.pick != 'none']
    for (s, k), g in C.groupby(['standard', 'pick']): later.append((s, ' '.join(f'{x:g}' for x in g.budget), k, A[k][(A[k].t >= cut) & (A[k].t < t1)], last, last, IV, N, pool, code))
    WE = W
elif FAM in ('mira_models', 'theta_models'):
    occ = SYS + ('b' if SYS == 'theta' else ''); E = Replay(f'{OCC}/occ_{occ}.npz', SYS); m = json.load(open(T + SYS + '_meta.json')); t0, t1, cut, N = m['t0'], m['t1'], m['cut'], int(m['n_units']); c30 = t0 + .3 * (t1 - t0); L = rd(SYS + '_losses').sort_values('S', ignore_index=True); L['inc'] = jc.incidents(L.S.values); jobs = rd(SYS + '_jobs'); IV = systems.interval(jobs, L, cut, E.cost, t0); first, last = L[(L.S >= c30) & (L.S < cut)], L[(L.S >= cut) & (L.S < t1)]
    z = np.load(f'{D}learn/{SYS}_scores.npz'); q = np.load(f'{D}learn/{SYS}_in.npz'); base, jat, hold = float(q['base']), q['jat'], q['holder']; hs = np.arange(int(np.floor((c30 - base) / 3600)), jat.shape[0]); busy = jat[hs][:, hold[E.order] if SYS == 'mira' else E.order] >= 0; cnt = busy.sum(1); EU = np.nonzero(busy)[1].astype('i4'); P1 = np.cumsum(cnt); pool = lambda b: (EU, P1 - cnt, P1); code = lambda g: ((g.t.values - base) / 3600).round().astype('i8') - hs[0]; del busy, jat; say(FAM, 'mean busy units', round(cnt[cnt > 0].mean()), 'of', len(hold), 'interval', IV / 60)
    def threshold(x, b, d):
        h, s = x[:, 0], x[:, 2]; mx = pd.Series(s).groupby(h).max(); u = np.sort(mx.unique()); lo, hi = 0, len(u); H = mx.index.values * 3600.
        while lo < hi:
            c = (lo + hi) // 2
            if jc.notifications(H[mx.values >= u[c]], W) <= b * d: hi = c
            else: lo = c + 1
        return u[lo] if lo < len(u) else np.inf
    SETS = {}
    for seed in (0, 1, 2):
        for b in B:
            c = {}
            for nm in ('job', 'hw', 'both'):
                f0 = z[f'top|{nm}|{seed}|cv|0']; x = f0[f0[:, 2] >= threshold(f0, b, (cut - c30) / DAY)]; g = jc.thin(pd.DataFrame(dict(t=base + x[:, 0] * 3600, unit=x[:, 1].astype(int), job=x[:, 3].astype(int))), W); g['nodes'] = E.nodes[g.job.values]
                if len(g): c[nm] = g
            SETS[f'{seed}|{b:g}'] = (c, first, first, IV, None, W, score(c, N, first, first, E.cost, IV, None, W)); G.append((f'{seed}|{b:g}', list(c)))
    WE = W
elif FAM == 'stampede':
    E = Replay(f'{OCC}/occ_stampede.npz', SYS); m = json.load(open(T + 'stampede_meta.json')); start, t1, cut, N = m['start'], m['t1'], m['cut'], int(m['n_units']); jobs = rd('stampede_jobs'); L, X = rd('stampede_losses'), rd('stampede_lost_jobs'); assert np.allclose(jobs.a.values, E.a) and np.allclose(jobs.nodes.values, E.nodes); A = rd('stampede_alerts'); at = pd.Index(jobs.job); assert at.is_unique
    for x in (L, X, A): x['job'] = at.get_indexer(x.job); assert (x.job >= 0).all()         # the engine numbers jobs by their row
    jobs['job'] = np.arange(len(jobs))
    for x in (L, X): x['inc'] = jc.incidents(x.S.values)
    IV = systems.interval(jobs, X[X.a.notna()], cut, E.cost); part = lambda d, lo, hi: d[(d.S >= lo) & (d.S < hi)]; first, last, bf, bl = part(L, start, cut), part(L, cut, t1), part(X, start, cut), part(X, cut, t1); tt, hh = [], []
    for f in sorted(glob.glob(D + 'fresco/m/score_*.npz')):
        z = np.load(f); s = z['t'] >= start; tt.append((z['t'][s] // 1800).astype('i4')); hh.append(np.searchsorted(E.hosts.astype(int), z['host'][s]).astype('i2'))
    tt, hh = np.concatenate(tt), np.concatenate(hh); k = np.lexsort((hh, tt)); tt, EU = tt[k], hh[k].astype('i4'); s0 = int(tt[0]); P0 = np.searchsorted(tt, np.arange(s0, int(tt[-1]) + 2)); pool = lambda b: (EU, P0[:-1], P0[1:]); code = lambda g: (g.t.values // 1800).astype('i8') - s0; del tt, hh; say('stampede scored host slots', len(EU), 'interval', IV / 60); SETS = {}; A['job'] = A.job.astype(int)
    for (s, b), g in A[A.part == 'cand'].groupby(['seed', 'budget']): c = {k: x for k, x in g.groupby('model')}; SETS[f'{s}|{b:g}'] = (c, first, bf, IV, None, W, score(c, N, first, bf, E.cost, IV, None, W)); G.append((f'{s}|{b:g}', list(c)))
    C = pd.read_csv('/mnt/project-files/paper2/results/final3/stampede_choice.csv'); C = C[C.pick != 'none']
    for r in C.itertuples(): later.append((r.standard, f'{r.seed}|{r.budget:g}', r.pick, A[(A.part == 'later') & (A.seed == r.seed) & (A.budget == r.budget) & (A.model == r.pick)], last, bl, IV, int(m['n_units_later']), pool, code))
    WE = W
else:
    TAG = FAM.split('_')[1]; E = Replay(f'{OCC}/occ_m100.npz', 'marconi100'); blocks = rd('marconi100_blocks').set_index('block'); N = int(round(blocks.units.mean())); A = rd(f'marconi100_alerts_{TAG}'); at = rd(f'marconi100_alert_jobs_{TAG}'); L = rd('marconi100_busy_losses'); L['inc'] = jc.incidents(L.S.values); L = L[L.a.notna() & (L.m > 0) & (L.job >= 0)]; ev = rd('marconi100_events').rename(columns={'t': 'S'}).assign(a=np.nan); ev = ev[ev.m > 0]; jobs = rd('marconi100_jobs'); known = pd.concat([rd('marconi100_busy_losses'), rd('marconi100_job_losses')]); known = known[known.a.notna()].sort_values('S').drop_duplicates('job'); IVF = {f: systems.interval(jobs, known, blocks.start[f], E.cost) for f in range(153, 159)}
    c_ = np.load('/tmp/pkg/repo/results/cache_main.npz'); TT, k0 = int(c_['T']), int(c_['t0']); key = np.load(f'{D}b4_{TAG}.npz')['key']; sl = (key % TT).astype('i4'); un = (key // TT).astype('i4'); k = np.argsort(sl, kind='stable'); sl, EU = sl[k], un[k]; P0 = np.searchsorted(sl, np.arange(TT + 1)); pool = lambda b: (EU, P0[:-1], P0[1:]); code = lambda g: np.rint(g.t.values / 900).astype('i8') - k0 - 1; del key, un, sl; say(FAM, 'scored node slots', len(EU), 'intervals', {f: v / 60 for f, v in IVF.items()}); WE = jc.Window(early=90, late=30); SETS = {}
    jx = at.groupby(['unit', 't'])[['job', 'nodes']].first(); C = pd.read_csv(f'/mnt/project-files/paper2/results/final3/m100_choice_{TAG}_partner_lost_node.csv'); C = C[C.pick != 'none']
    def hist(f, b, s): x = A[(A['set'] == s) & (A.budget == b)]; return pd.concat(([x[(x.fold == 153) & (x.part == 'v')]] if f > 153 else []) + [x[(x.fold == q) & (x.part == 't')] for q in range(153, f - 1)] + [x[(x.fold == f) & (x.part == 'v')]])
    def sc(c, f, bl):
        t = {}
        for k, g in c.items(): aj = at.merge(g[['unit', 't']].drop_duplicates(), on=['unit', 't'])[['t', 'job', 'nodes']]; l_, e_ = L[L.block.isin(bl)], ev[ev.block.isin(bl)]; r = jc.evidence(g, l_, N, W, aj); h, p = jc.caught(g, e_, N, WE, need_job=False); _, sp, v = jc.bill(aj, l_, E.cost, IVF[f], W); t[k] = dict(hits=r['hits'], lam=r['expected'], p=r['p'], ev=int(h.sum()), lam_ev=p.sum(), spent=sp, saved=v.sum())
        return pd.DataFrame(t).T
    for f in range(153, 159):
        for b in B: c = {s: hist(f, b, s) for s in 'ABC'}; c = {k: g for k, g in c.items() if len(g)}; bl = list(range(152, f)); SETS[f'{f}|{b:g}'] = (c, L[L.block.isin(bl)], L[L.block.isin(bl)], IVF[f], ev[ev.block.isin(bl)], WE, sc(c, f, bl)); G.append((f'{f}|{b:g}', list(c)))
    for r in C.itertuples(): x = A[(A['set'] == r.pick) & (A.budget == r.budget) & (A.fold == r.fold) & (A.part == 't')]; later.append((r.standard, f'{r.fold}|{r.budget:g}', r.pick, x, L[L.block == r.fold], L[L.block == r.fold], IVF[r.fold], N, pool, code))
say('candidate sets', len(G)); bad = 0; real, REP = [], {}
for g, (c, l1, l2, iv, ev_, evw, tab) in SETS.items():
    E.losses(l1, iv, None if l2 is l1 else l2); E.events(ev_ if ev_ is not None else pd.DataFrame(dict(unit=[], S=[])), evw.early, evw.late)
    for k, x in c.items():
        bc = code(x); chk = E.run(x.t.values, x.unit.values, bc, pool(bc), 1, 0, 0).iloc[0]; w = tab.loc[k]; ok = chk.hits == w.hits and chk.events == w.ev and abs(chk.spent - w.spent) < 1e-3 * max(1, w.spent) and abs(chk.saved - w.saved) < 1e-3 * max(1, w.saved); bad += not ok
        if not ok and bad < 6: print('differs', g, k, 'engine', chk.round(1).to_dict(), 'toolkit', w.round(1).to_dict(), flush=True)
        r = E.run(x.t.values, x.unit.values, bc, pool(bc), R, hash((g, k)) % 2**31, mode); REP[g, k] = r; real.append(dict(set=g, cand=k, alerts=len(x), hits=w.hits, lam=w.lam, p=w.p, random_hits=r.hits.mean(), p_replay=(1 + (r.hits >= max(w.hits, 1)).sum()) / (R + 1) if w.hits else 1., events=w.ev, lam_ev=w.lam_ev, random_events=r.events.mean(), spent=w.spent, random_spent=r.spent.mean(), saved=w.saved, random_saved=r.saved.mean(), p_saved=(1 + (r.saved >= w.saved - 1e-9).sum()) / (R + 1)))
say('candidates', len(real), 'that differ from the toolkit', bad); Z = pd.DataFrame(real); Z.to_csv(f'{O}/real_{FAM}_{MODE}.csv', index=False); out = []; name = lambda g: g if g in SETS else ''
for g, ks in G:
    s = name(g); tab = SETS[s][6]; any_ = {}
    for k in ks:
        for std, v in passes(REP[s, k], tab.lam[k], len(ks), tab.lam_ev[k] if SETS[s][4] is not None else None).items(): any_[std] = any_.get(std, np.zeros(R, bool)) | v
    for std, v in any_.items(): out.append(dict(choice=g, standard=std, candidates=len(ks), false=v.mean(), vec=v))
F = pd.DataFrame(out); S = F.groupby('standard', sort=False).agg(choices=('false', 'size'), per_choice=('false', 'mean'), worst=('false', 'max'), any_choice=('vec', lambda v: np.any(np.stack(v), 0).mean())); S.to_csv(f'{O}/false_{FAM}_{MODE}.csv'); F.drop(columns='vec').to_csv(f'{O}/false_by_choice_{FAM}_{MODE}.csv', index=False); print(S.round(4).to_string())
Z['same'] = True
for g, ks in G:
    s = name(g); q = Z[(Z.set == s) & Z.cand.isin(ks)]; Z.loc[q.index, 'same'] &= (q.p < .05 / len(ks)) == (q.p_replay < .05 / len(ks))
print('ratio of random hits to the Poisson mean', round(Z.random_hits.sum() / Z.lam.sum(), 3), '| test 1 the same with both p-values', f'{Z.same.sum()} of {len(Z)}'); print(Z[~Z.same].round(4).to_string() if (~Z.same).any() else '')
if later:
    o = []
    for std, b, k, x, l1, l2, iv, n, pool, code in later:
        if not len(x) or not len(l2): o.append(dict(standard=std, choice=b, pick=k, alerts=len(x), hits=0, saved=0., spent=0.)); continue
        E.losses(l1, iv, None if l2 is l1 else l2); E.events(pd.DataFrame(dict(unit=[], S=[])), 90, 15); bc = code(x); w = E.run(x.t.values, x.unit.values, bc, pool(bc), 1, 0, 0).iloc[0]; r = E.run(x.t.values, x.unit.values, bc, pool(bc), R, 7, mode); o.append(dict(standard=std, choice=b, pick=k, alerts=len(x), hits=w.hits, random_hits=r.hits.mean(), p_hits=(1 + (r.hits >= w.hits).sum()) / (R + 1), checkpoints=w.checkpoints, spent=w.spent, random_spent=r.spent.mean(), saved=w.saved, random_saved=r.saved.mean(), random_q50=r.saved.median(), random_q95=r.saved.quantile(.95), p_saved=(1 + (r.saved >= w.saved - 1e-9).sum()) / (R + 1), net=w.saved - w.spent, random_net=(r.saved - r.spent).mean()))
    Y = pd.DataFrame(o); Y.to_csv(f'{O}/later_{FAM}_{MODE}.csv', index=False); print(Y.groupby('standard', sort=False)[[c for c in ('hits', 'random_hits', 'spent', 'random_spent', 'saved', 'random_saved', 'net', 'random_net') if c in Y]].sum().round(1).to_string()); print(Y.round(3).head(12).to_string())
say('done')
