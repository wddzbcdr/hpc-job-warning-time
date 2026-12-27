"""Addendum U, step 2: clocks, opportunity, share of events that hit a job, signal before the loss, best interval (U1-U4, U10).
usage: y2_intrepid.py TABLE_DIR RAS_PARQUET OUT_DIR"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/tmp/tk2')
import jobclock as jc
D, RAS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
m = json.load(open(D + '/intrepid_meta.json')); t0, t1, cut = m['t0'], m['t1'], m['cut']
J = pd.read_parquet(D + '/intrepid_jobs.parquet'); ev = pd.read_parquet(D + '/intrepid_events.parquet')
CK = jc.checkpoint_minutes(2, 1.25, 84, share=.3, nodes_per_link=64)
res = {}
for name in ('losses', 'losses_nofifo', 'losses_io'):
    L = pd.read_parquet(f'{D}/intrepid_{name}.parquet'); inc = L.inc.values
    med = lambda v: (np.median(pd.Series(v).groupby(inc).median()), *jc.bootstrap_by_group(np.arange(L.inc.nunique()), lambda i: np.median(pd.Series(v).groupby(inc).median().values[i])))
    job_lag, task_lag, ran = (L.E - L.S) / 60, (L.te - L.S) / 60, (L.S - L.a) / 60
    print(f'== {name}: jobs {len(L)}, incidents {L.inc.nunique()}, without a node card {int((L.unit < 0).sum())}')
    print('U1 job end minus loss, min: median (95%)', np.round(med(job_lag), 2), '| >=5 min', round((job_lag >= 5).groupby(inc).mean().mean(), 3), '>=15', round((job_lag >= 15).groupby(inc).mean().mean(), 3), '| task end', np.round(med(task_lag), 2), 'task ended within 10 min', round((task_lag <= 10).mean(), 3), 'within 60', round((task_lag <= 60).mean(), 3))
    print('   quantiles of the task lag', np.round(np.quantile(task_lag, [.1, .25, .5, .75, .9]), 2), 'jobs with several tasks', round((L.COBALT_NUM_TASKS.astype(float) > 1).mean(), 3))
    print('U2 share of incidents whose jobs had run for x min', jc.ceiling(L, leads=(5, 15, 30, 60))[['lead', 'incidents', 'lo', 'hi']].round(3).to_dict('records'))
    print('U10 with one checkpoint', jc.ceiling(L, leads=(5, 15, 30, 60), checkpoint=CK)[['lead', 'incidents', 'lo', 'hi', 'work']].round(3).to_dict('records'))
    print('   nodes', np.quantile(L.nodes, [.1, .5, .9]), 'checkpoint min', np.round(np.quantile(CK(L.nodes.values), [.1, .5, .9]), 2), 'ran h', np.round(np.quantile(ran / 60, [.1, .5, .9]), 2))
    if name == 'losses': print(L.groupby('CTLACTION').agg(n=('S', 'size'), task_lag=('S', lambda s: round(float(np.median(task_lag[s.index])), 2)), job_lag=('S', lambda s: round(float(np.median(job_lag[s.index])), 2))).sort_values('n', ascending=False).to_string())
L = pd.read_parquet(D + '/intrepid_losses.parquet')
pi, hit = jc.job_share(ev.t.values, ev.unit.values, L[L.unit >= 0]); print('U3 pi', round(pi, 4), 'of', len(ev), 'ratio needed', round(jc.recall_ratio_needed(pi), 1), 'first part', round(hit[ev.t.values < cut].mean(), 4), 'last part', round(hit[ev.t.values >= cut].mean(), 4))
# U4: an ERROR event on the failing card 15-90 min before the loss against other windows of the same job
r = pd.read_parquet(RAS, columns=['SEVERITY', 'EVENT_TIME', 'LOCATION']); r = r[r.SEVERITY.str.strip() == 'ERROR']; g = r.LOCATION.str.strip().str.extract(r'^R(\d)(\d)-M(\d)-N(\d\d)').astype(float); r['card'] = ((8 * g[0] + g[1]) * 2 + g[2]) * 16 + g[3]; r = r[r.card.notna()]
r['t'] = (pd.to_datetime(r.EVENT_TIME.str.strip(), format='ISO8601') - pd.Timestamp('2012-01-01')).dt.total_seconds(); by = {int(k): np.sort(x.values) for k, x in r.groupby('card').t}
def seen(u, lo, hi): x = by.get(int(u), np.array([])); return np.searchsorted(x, hi, 'right') > np.searchsorted(x, lo, 'left')
rows = []
for x in L[(L.unit >= 0)].itertuples():
    lo, hi = max(x.S - 5400, x.a), x.S - 900
    if hi <= lo: continue
    now = seen(x.unit, lo, hi); w = hi - lo; other = []; e = lo - 1
    while e - w >= x.a: other.append(seen(x.unit, e - w, e)); e -= w
    rows.append((x.inc, now, np.mean(other) if other else np.nan))
q = pd.DataFrame(rows, columns=['inc', 'now', 'other']); p = q.dropna(); f = lambda i: (p.now.values[i].astype(float) - p.other.values[i]).mean()
print('U4 failing card with an ERROR event 15-90 min before', round(q.now.mean(), 3), 'of', len(q), '| paired jobs', len(p), 'before', round(p.now.mean(), 3), 'other times', round(p.other.mean(), 3), 'difference', round(f(np.arange(len(p))), 3), np.round(jc.bootstrap_by_group(p.inc.values, f), 3))
# best single interval on the first part
F, Jf = L[L.S < cut], J[(J.a >= t0) & (J.a < cut)]; best = jc.best_interval(Jf, F, CK); print('best interval, hours', best / 60)
for h in (1, 2, 4, 8, 12, 16, 24, 36, 48, np.inf):
    u, s, l = jc.schedule_cost(Jf, F, CK, h * 60); ul, sl, ll = jc.schedule_cost(J[(J.a >= cut) & (J.a < t1)], L[L.S >= cut], CK, h * 60); print('  every', h, 'h: first part', round(100 * (s + l) / u, 3), '% later', round(100 * (sl + ll) / ul, 3), '%')
print('no checkpoint, lost share later', round(100 * ll / ul, 3), '%', 'interrupted incidents per year', round(L.inc.nunique() / ((t1 - t0) / 86400 / 365), 1))
