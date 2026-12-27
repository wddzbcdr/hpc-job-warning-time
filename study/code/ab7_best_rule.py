"""Test 1 with a finer null for the best rules of Mira: 1,000 replays cannot resolve the limit 0.05/K = 0.0003, so the rules whose replay probability is below 0.01 are replayed again, more often.
usage: ab7_best_rule.py OCC_DIR OUT.csv REPLAYS free|rack"""
import sys, json, time; sys.path.insert(0, '/mnt/project-files/paper2/code'); from replay_engine import *
OCC, OUT, R, MODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]; mode = dict(free=1, rack=2)[MODE]; T = '/mnt/project-files/paper2/data/tables/'; W = jc.Window(); T0 = time.time()
rd = lambda n: pd.read_parquet(T + n + '.parquet')
E = Replay(f'{OCC}/occ_mira.npz', 'mira'); m = json.load(open(T + 'mira_meta.json')); t0, t1, cut, N = m['t0'], m['t1'], m['cut'], int(m['n_units'])
L = rd('mira_losses').sort_values('S', ignore_index=True); L['inc'] = jc.incidents(L.S.values); jobs = rd('mira_jobs'); IV = systems.interval(jobs, L, cut, E.cost, t0); first = L[(L.S >= t0) & (L.S < cut)]
used = np.flatnonzero(np.diff(E.ptr) > 0); all_u = np.flatnonzero(np.isin(E.holder, used)).astype('i4'); pool = lambda b: (all_u, np.zeros(b.max() + 1, 'i8'), np.full(b.max() + 1, len(all_u)))
A = rd('mira_alerts'); real = pd.read_csv(f'/mnt/project-files/paper2/results/replay/real_mira_{MODE}.csv').set_index('cand'); out = []
E.losses(first, IV, None); E.events(pd.DataFrame(dict(unit=[], S=[])), 90, 15)
for k in real.index[real.p_replay < .01]:
    g = A[(A.rule == k) & (A.t >= t0) & (A.t < cut)]; bc = (g.t.values // 60).astype('i8') - int(t0 // 60); w = E.run(g.t.values, g.unit.values, bc, pool(bc), 1, 0, 0).iloc[0]; assert w.hits == real.hits[k]
    n = c = 0; s = 0.; size = 20000
    while n < R: r = E.run(g.t.values, g.unit.values, bc, pool(bc), size, 1000 + n // size, mode); c += int((r.hits >= w.hits).sum()); s += r.hits.sum(); n += size
    out.append(dict(rule=k, alerts=len(g), hits=w.hits, expected=real.lam[k], p_poisson=real.p[k], replays=n, random_hits=s / n, as_many=c, p_replay=(1 + c) / (n + 1), limit=.05 / len(real))); print(out[-1], round(time.time() - T0), flush=True)
pd.DataFrame(out).to_csv(OUT, index=False)
