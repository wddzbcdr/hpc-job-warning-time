"""Addendum U, step 3: controls of the two tests on Intrepid (U7, U8) and the operator without tests (U9).
Positive control: a useful predictor (30-40 min before losses that hit a job) and a useless one (before fatal events that hit no job),
same recall, precision 0.5, compete with the real candidates. Negative control: all real warnings moved by one random time.
usage: y3_intrepid.py TABLE_DIR OUT_DIR [repetitions] [shifts]"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import poisson
sys.path.insert(0, '/tmp/tk2')
import jobclock as jc
D, OUT = sys.argv[1], sys.argv[2]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 200; SHIFTS = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
m = json.load(open(D + '/intrepid_meta.json')); t0, t1, cut, N = m['t0'], m['t1'], m['cut'], m['n_units']; W = jc.Window(); DAY = 86400.; H = 480.
CK = jc.checkpoint_minutes(2, 1.25, 84, share=.3, nodes_per_link=64)
J = pd.read_parquet(D + '/intrepid_jobs.parquet'); rows = pd.read_parquet(D + '/intrepid_rows.parquet').merge(J[['job', 'nodes']], on='job').rename(columns={'mp': 'unit'})
IDX = jc.JobIndex(rows)
def on_jobs(g): return IDX.at(g.assign(unit=g.unit // 16))
A = pd.read_parquet(D + '/intrepid_alerts.parquet'); L = pd.read_parquet(D + '/intrepid_losses.parquet').sort_values('S', ignore_index=True); first = L[L.S < cut].reset_index(drop=True); last = L[L.S >= cut].reset_index(drop=True)
al = {k: g[(g.t >= t0) & (g.t < cut)] for k, g in A.groupby('rule')}; rate = {k: jc.notifications(g.t.values, W) / ((cut - t0) / DAY) for k, g in al.items()}; al = {k: g for k, g in al.items() if len(g) and rate[k] <= 5}
aj = {k: g.loc[g.job >= 0, ['t', 'job', 'nodes']] for k, g in al.items()}
look = al[max(al, key=lambda k: len(al[k]))]; chk = on_jobs(look); print('job lookup agrees with the stored one', len(chk) == (look.job >= 0).sum(), len(chk), (look.job >= 0).sum())
G1 = ['hits', 'jobs', 'expected', 'p', 'notifications']; G2 = G1 + ['saved', 'saved_low', 'saved_high', 'spent']
real = jc.score(al, first, N, W, checkpoint=CK, alert_jobs=aj, interval=H)
# U9: largest saved minus spent by point estimate, no test
later = {k: g[(g.t >= cut) & (g.t < t1)] for k, g in A.groupby('rule')}; net = (real.saved - real.spent)
for b in (.1, .25, .5, 1, 2, 5):
    f = [k for k in al if rate[k] <= b]; k = net.loc[f].idxmax(); print('U9 budget', b, 'candidates', len(f), 'best net', k, round(net[k], 2), '-> deploys' if net[k] > 0 else '-> deploys nothing')
# events: hit a job or not
ev = pd.read_parquet(D + '/intrepid_events.parquet'); ev = ev[(ev.t >= t0) & (ev.t < cut)].rename(columns={'t': 'S'}).assign(a=np.nan); empty = ev[~ev.job.astype(bool)].drop(columns='job').reset_index(drop=True); empty['inc'] = np.arange(len(empty)); allev = ev.drop(columns='job').reset_index(drop=True); allev['inc'] = np.arange(len(allev))
def evhits(g):
    if not len(g): return 0, 1.
    h, p = jc.caught(g, allev, N, W, need_job=False); return int(h.sum()), poisson.sf(h.sum() - 1, p.sum()) if h.any() else 1.
EV = {k: evhits(g) for k, g in al.items()}
def single(e, r, prec, b, rng):
    pick = np.flatnonzero(rng.random(len(e)) < r); t = e.S.values[pick] - rng.uniform(30, 40, len(pick)) * 60; g = (t >= t0) & (t < cut); t, u = t[g], e.unit.values[pick][g]; n = int(np.ceil(len(t) * (1 / prec - 1))); t = np.r_[t, rng.uniform(t0, cut, n)]; u = np.r_[u, rng.integers(0, N, n)]
    x = jc.notifications(t, W) / ((cut - t0) / DAY) if len(t) else 0
    if x > b: k = rng.random(len(t)) < b / x; t, u = t[k], u[k]
    return pd.DataFrame(dict(t=t, unit=u.astype(int))).sort_values('t', ignore_index=True)
rng = np.random.default_rng(21); out = []
for r in (.1, .2, .4, .8):
    for rep in range(REPS):
        for b in (.1, .25, .5, 1):
            syn = {'useful': jc.synthetic(first, r, .5, N, t0, cut, rng, budget=b, w=W), 'useless': single(empty, r, .5, b, rng)}
            t = jc.score(syn, first, N, W, checkpoint=CK, alert_jobs={k: on_jobs(g) for k, g in syn.items()}, interval=H); fit = [k for k in al if rate[k] <= b]; T = pd.concat([real.loc[fit], t])
            c1, c2 = jc.choose(T[G1])[0], jc.choose(T[G2])[0]; E = {**{k: EV[k] for k in fit}, **{k: evhits(g) for k, g in syn.items()}}; ok = {k: v for k, v in E.items() if v[1] < .05}; ce = max(ok, key=lambda k: ok[k][0]) if ok else None
            name = lambda c: c if c in syn else ('none' if c is None else 'real'); out.append(dict(recall=r, budget=b, events=name(ce), test1=name(c1), both=name(c2), hits=t.hits['useful'], saved=t.saved['useful'], low=t.saved_low['useful'], spent=t.spent['useful']))
C = pd.DataFrame(out); C.to_csv(OUT + '/intrepid_control.csv', index=False); sh = lambda col, v: (col, lambda x: (x == v).mean())
f = dict(events_useful=sh('events', 'useful'), events_useless=sh('events', 'useless'), test1_useful=sh('test1', 'useful'), test1_useless=sh('test1', 'useless'), both_useful=sh('both', 'useful'), both_useless=sh('both', 'useless'), both_real=sh('both', 'real'), hits=('hits', 'mean'), low=('low', 'mean'), spent=('spent', 'mean'))
print('U7'); print(C.groupby('recall').agg(**f).round(3).to_string()); print(C.groupby(['recall', 'budget']).agg(**f).round(3).to_string())
# U8
rng = np.random.default_rng(22); res = []
for s in range(SHIFTS):
    sa = jc.shifted(al, t0, cut, rng); sj = {k: on_jobs(g[['t', 'unit']]) for k, g in sa.items()}; t = jc.score(sa, first, N, W, checkpoint=CK, alert_jobs=sj, interval=H)
    for b in (.1, .25, .5, 1, 2, 5):
        q = t.loc[[k for k in al if rate[k] <= b]]; res.append(dict(shift=s, budget=b, each=jc.choose(q[G1], family=1)[0] is not None, test1=jc.choose(q[G1])[0] is not None, both=jc.choose(q[G2])[0] is not None, net=bool((q.saved - q.spent).max() > 0)))
S = pd.DataFrame(res); S.to_csv(OUT + '/intrepid_shifts.csv', index=False); print('U8 share of shifted trials with a deployment'); print(S.groupby('budget')[['each', 'test1', 'both', 'net']].mean().round(4).to_string())
