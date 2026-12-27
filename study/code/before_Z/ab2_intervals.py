"""Addendum Y1 and Y2: best single checkpoint interval per system and per way of storing the checkpoint, from all data and from the data known when a choice is made.
Also: what a checkpoint costs, how many incidents leave time for it, and what a warning 5 minutes ahead keeps on Marconi100. usage: ab2_intervals.py TABLES_DIR OUT_DIR"""
import sys, json, numpy as np, pandas as pd; D, O = sys.argv[1:3]; sys.path.insert(0, '/mnt/project-files/paper2/toolkit'); import jobclock as jc
rd = lambda n: pd.read_parquet(f'{D}/{n}.parquet'); H = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, np.inf); rows = []; one = lambda x: x.sort_values('S').drop_duplicates('job') if 'job' in x else x
SCH = dict(marconi100=dict(local=(320, 2, np.inf, .3, 1), partner=(320, 2, np.inf, .6, 1), shared=(320, 2, 50, .3, 1)), mira=dict(shared=(16, 4, 240, .3, 128)), theta=dict(shared=(208, 1, 172, .3, 1)), intrepid=dict(shared=(2, 1.25, 84, .3, 64)), stampede=dict(shared=(32, 1, 150, .3, 1)))
def curve(jobs, lost, ck): return {h: jc.schedule_cost(jobs, lost, ck, h * 60)[1:] for h in H}
def add(sysn, sch, when, jobs, lost, ck, use=None):
    c = curve(jobs, lost, ck); tot = {h: sum(v) for h, v in c.items()}; b = min(tot, key=tot.get); near = [h for h in H if tot[h] <= 1.02 * tot[b]]; r = dict(system=sysn, scheme=sch, data=when, best=b, within2pct=f'{min(near)}-{max(near)}', spent=c[b][0], lost=c[b][1], used=float((jobs.nodes * (jobs.e - jobs.a)).sum() / 3600), jobs_lost=len(one(lost)))
    rows.append(r); print(sysn, sch, when, 'best', b, 'h, within 2%:', r['within2pct'], 'jobs lost', r['jobs_lost'], flush=True); return b
J, L, B = rd('marconi100_jobs'), rd('marconi100_busy_losses'), rd('marconi100_blocks').set_index('block'); L['inc'] = jc.incidents(L.S.values, 30.0); L = L[L.a.notna()]; N = rd('marconi100_job_losses'); N['inc'] = jc.incidents(N.S.values, 30.0)
print('Marconi100: jobs', len(J), 'columns', list(J.columns), '| busy losses', len(L), 'jobs', L.job.nunique(), 'incidents', L.inc.nunique())
for s, (mem, bw, sysbw, sh, k) in SCH['marconi100'].items():
    ck = jc.checkpoint_minutes(mem, bw, sysbw, share=sh, nodes_per_link=k); add('marconi100', s, 'all', J, L, ck)
    for f in range(153, 159): add('marconi100', s, f'before block {f}', J[J.a < B.start[f]], L[L.S < B.start[f]], ck)
for s in ('mira', 'theta', 'intrepid'):
    j, l, m = rd(s + '_jobs'), rd(s + '_losses'), json.load(open(f'{D}/{s}_meta.json')); (mem, bw, sysbw, sh, k) = SCH[s]['shared']; ck = jc.checkpoint_minutes(mem, bw, sysbw, share=sh, nodes_per_link=k); l = l[l.a.notna()]
    add(s, 'shared', 'all', j, l, ck); add(s, 'shared', 'selection part', j[(j.a >= m['t0']) & (j.a < m['cut'])], l[(l.S >= m['t0']) & (l.S < m['cut'])], ck)
j, l, m = rd('stampede_jobs'), rd('stampede_lost_jobs'), json.load(open(f'{D}/stampede_meta.json')); ck = jc.checkpoint_minutes(32, 1, 150, share=.3); add('stampede', 'shared', 'all', j, l, ck); add('stampede', 'shared', 'before the later part', j[j.a < m['cut']], l[l.S < m['cut']], ck); add('stampede', 'shared', 'selection part', j[(j.a >= m['start']) & (j.a < m['cut'])], l[(l.S >= m['start']) & (l.S < m['cut'])], ck)
R = pd.DataFrame(rows); R.to_csv(O + '/intervals.csv', index=False)
# Marconi100: recoverable checkpoints and the time that is left
F = N.sort_values('S').drop_duplicates('job'); F['run'] = (F.S - F.a) / 60; q = []; rng = np.random.default_rng(0)
def boot(v, g): x = pd.Series(np.asarray(v, float)).groupby(np.asarray(g)).mean().values; b = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); return x.mean(), *np.quantile(b, [.025, .975]), len(x)
for s, (mem, bw, sysbw, sh, k) in SCH['marconi100'].items():
    ck = jc.checkpoint_minutes(mem, bw, sysbw, share=sh, nodes_per_link=k); c = np.asarray(ck(F.nodes.values))
    for lead in (5, 15, 30, 60):
        ok = (F.run.values >= lead) & (c <= lead); q.append(dict(scheme=s, lead=lead, what='incidents: job runs and checkpoint fits', **dict(zip(('value', 'lo', 'hi', 'n'), boot(ok, F.inc))))); w = F.nodes.values * np.maximum(F.run.values, 0); q.append(dict(scheme=s, lead=lead, what='work kept, share of all work lost', value=(F.nodes.values * np.where(ok, F.run.values - lead, 0)).sum() / w.sum(), n=len(F)))
    q.append(dict(scheme=s, what='minutes of one checkpoint: median, largest', value=np.median(c), hi=c.max(), n=len(c)))
m = L.groupby(['inc', 'job']).unit.nunique(); q.append(dict(scheme='-', what='lost jobs with two or more nodes lost in the incident', value=(m >= 2).mean(), n=len(m))); x = L[L.nodes == 1]; q.append(dict(scheme='-', what='lost jobs on a single node', value=x.job.nunique() / L.job.nunique(), n=L.job.nunique()))
Q = pd.DataFrame(q); Q.to_csv(O + '/m100_schemes.csv', index=False); print(Q.round(3).to_string())
