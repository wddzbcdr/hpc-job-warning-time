"""Addendum U, step 1: losses, counted events, candidate warnings and jobs of Intrepid (Blue Gene/P) as plain tables for the toolkit.
Reads the public ALCF files; writes intrepid_{losses,events,alerts,jobs}.parquet and intrepid_meta.json.
usage: y1_intrepid.py DOWNLOAD_DIR RAS_PARQUET OUT_DIR"""
import glob, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/tmp/tk2')
import jobclock as jc

DL, RAS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
T0, P0, P1 = pd.Timestamp('2012-01-01'), pd.Timestamp('2012-11-01'), pd.Timestamp('2014-01-01')
sec = lambda s: (pd.to_datetime(s, format='ISO8601') - T0).dt.total_seconds()
HARD = ('_bgp_unit_ddr', '_bgp_unit_ppc450', '_bgp_unit_collective', '_bgp_unit_snoop', '_bgp_unit_l3', '_bgp_unit_torus',
        '_bgp_unit_dma', '_bgp_unit_serdes', 'bg_subcomp_e10000', 'PALOMINO', 'PALOMINO_N', 'PALOMINO_L', 'PALOMINO_S', 'BPC_CHIP', 'BPL_CHIP')

# ---- events, tasks, jobs
r = pd.read_parquet(RAS)
for c in ('MSG_ID', 'CATEGORY', 'CTLACTION', 'LOCATION', 'SEVERITY', 'JOBID', 'BLOCK'):
    r[c] = r[c].str.strip()
r['t'] = sec(r.EVENT_TIME)
r['task'] = pd.to_numeric(r.JOBID, errors='coerce')
th = pd.concat([pd.read_csv(p, usecols=['CONTROLSYSTEM_TASKID', 'LOCATION', 'TIME_START', 'TIME_END', 'COBALT_JOBID'], dtype=str)
                for p in sorted(glob.glob(DL + '/ANL-ALCF-TH-INTREPID_201[23]*.gz'))])
th['task'] = pd.to_numeric(th.CONTROLSYSTEM_TASKID); th['ts'], th['te'] = sec(th.TIME_START), sec(th.TIME_END)
th = th.dropna(subset=['task']).drop_duplicates('task').set_index('task')
J = pd.concat([pd.read_csv(p, usecols=['COBALT_JOBID', 'LOCATION', 'NODES_USED', 'START_TIMESTAMP', 'END_TIMESTAMP', 'COBALT_NUM_TASKS'], dtype=str)
               for p in sorted(glob.glob(DL + '/ANL-ALCF-DJC-INTREPID_201[234]*.gz'))])
J['a'], J['e'], J['nodes'] = sec(J.START_TIMESTAMP), sec(J.END_TIMESTAMP), J.NODES_USED.astype(float)
J = J.dropna(subset=['a', 'e', 'LOCATION']).drop_duplicates('COBALT_JOBID')
J = J[(J.e > J.a) & (J.nodes > 0)].sort_values('a').reset_index(drop=True); J['job'] = np.arange(len(J))

# ---- partitions to midplanes (80) and node cards (1,280)
def midplanes(p):
    m = re.match(r'^(?:ANL|MESH|PASS_R(\d))-R(\d)(\d)(?:-M(\d)|-R(\d)(\d))?-(\d+)$', p)
    if not m: return ()
    skip, r0, c0, mp, r1, c1, n = m.groups(); r0, c0 = int(r0), int(c0); r1, c1 = int(r1 or r0), int(c1 or c0)
    out = [(8 * y + x) * 2 + k for y in range(r0, r1 + 1) if skip is None or y != int(skip) for x in range(c0, c1 + 1) for k in ((int(mp),) if mp else (0, 1))]
    assert len(out) * 512 == int(n), p
    return tuple(out)
MP = {p: midplanes(p) for p in J.LOCATION.unique()}
print('partitions', len(MP), 'not decoded', [p for p in MP if not MP[p]])
J['units'] = [16 * len(MP[p]) for p in J.LOCATION]; assert (J.units * 32 == J.nodes).mean() > .99
def card(loc):
    m = loc.str.extract(r'^R(\d)(\d)-M(\d)-N(\d\d)').astype(float)
    return ((8 * m[0] + m[1]) * 2 + m[2]) * 16 + m[3]
r['card'] = card(r.LOCATION)
print('node cards seen', int(r.card.nunique()), 'largest number', r.card.max())

# ---- 1. time zone
g = r[r.task.notna()].join(th[['ts', 'te']], on='task', how='inner'); inside = {h: float(((g.t + 3600 * h >= g.ts) & (g.t + 3600 * h <= g.te)).mean()) for h in (0, 1, -1, 5, -5, 6, -6)}
shift = max(inside, key=inside.get); print('share of events inside their task by shift (hours)', {k: round(v, 3) for k, v in inside.items()}, '-> shift', shift)
r['t'] += 3600 * shift
t0, t1 = (P0 - T0).total_seconds(), (P1 - T0).total_seconds(); cut = t0 + .6 * (t1 - t0)

# ---- 2. losses: first fatal hardware event of a running task
def losses(ev, name):
    f = ev.join(th[['ts', 'te', 'COBALT_JOBID']], on='task', how='inner'); n0 = f.task.nunique(); f = f[(f.t >= f.ts) & (f.t <= f.te)].sort_values('t'); n1 = f.task.nunique()
    x = f.drop_duplicates('task').merge(J[['COBALT_JOBID', 'job', 'a', 'e', 'nodes', 'units', 'COBALT_NUM_TASKS']], on='COBALT_JOBID', how='left')
    print(name, ': tasks named by an event', n0, 'event inside the run', n1, 'with a job row', int(x.job.notna().sum()))
    x = x[x.job.notna() & (x.a <= x.t) & (x.t <= x.e + 600)].drop_duplicates('job').rename(columns={'t': 'S', 'e': 'E', 'card': 'unit'})
    x['unit'] = x.unit.fillna(-1).astype(int); x['job'] = x.job.astype(int); x['inc'] = jc.incidents(x.S.values)
    return x[['job', 'S', 'unit', 'a', 'E', 'nodes', 'units', 'ts', 'te', 'CATEGORY', 'CTLACTION', 'COBALT_NUM_TASKS', 'inc']].reset_index(drop=True)
fatal = r[(r.SEVERITY == 'FATAL') & (r.t >= t0) & (r.t < t1)]
own = fatal[fatal.task.notna()]
L = losses(own[own.CATEGORY.isin(HARD)], 'hardware')
L2 = losses(own[own.CATEGORY.isin(HARD) & (own.CTLACTION != '_bgp_err_collective_lcl_fifos_not_empty')], 'hardware without the FIFO message')
L3 = losses(own[own.CATEGORY.isin(HARD + ('_bgp_unit_ciod',)) | (own.CTLACTION == 'bg_code_panic')], 'hardware and I/O nodes')
for n, x in (('losses', L), ('losses_nofifo', L2), ('losses_io', L3)):
    x.to_parquet(f'{OUT}/intrepid_{n}.parquet'); print(n, 'jobs', len(x), 'incidents', x.inc.nunique(), 'first part', x[x.S < cut].inc.nunique(), 'last part', x[x.S >= cut].inc.nunique())

# ---- 5. counted events: fatal, on a node card, first after 24 quiet hours
c = fatal[fatal.card.notna()].sort_values(['card', 't']); c = c[~(c.groupby('card').t.diff() < 86400)]
own_cards = L[L.unit >= 0]; ev = pd.DataFrame(dict(t=c.t.values, unit=c.card.astype(int).values)); ev['job'] = jc.job_share(ev.t.values, ev.unit.values, own_cards)[1]
ev.to_parquet(f'{OUT}/intrepid_events.parquet'); print('fatal events on node cards', int(fatal.card.notna().sum()), 'counted', len(ev), 'hit a job', int(ev.job.sum()))

# ---- 6. candidates: ERROR message at least c times on a node card within 60 minutes
e = r[(r.SEVERITY == 'ERROR') & r.card.notna() & (r.t >= t0) & (r.t < t1)].sort_values(['MSG_ID', 'card', 't']); out = []
print('error events on node cards', len(e), 'messages', e.MSG_ID.nunique(), 'in the first part', e[e.t < cut].MSG_ID.nunique())
for (m, u), g in e.groupby(['MSG_ID', 'card']):
    t = g.t.values
    for k in (1, 3, 10, 30):
        if len(t) < k: break
        quiet = -np.inf
        for i in range(k - 1, len(t)):
            if t[i] - t[i - k + 1] <= 3600 and t[i] >= quiet: out.append((f'{m} c={k}', t[i], int(u))); quiet = t[i] + 3600
A = pd.DataFrame(out, columns=['rule', 't', 'unit']); seen = A[A.t < cut].rule.unique(); A = A[A.rule.isin(seen)].reset_index(drop=True)

# ---- 7. the job on the card
rows = pd.DataFrame([(p, a, e_, j) for loc, a, e_, j in zip(J.LOCATION, J.a, J.e, J.job) for p in MP[loc]], columns=['mp', 'a', 'e', 'job']).sort_values(['mp', 'a'])
by = {p: (x.a.values, x.e.values, x.job.values) for p, x in rows.groupby('mp')}
over = sum(int((x[1][:-1] > x[0][1:] + 60).sum()) for x in by.values()); print('rows of midplanes', len(rows), 'overlapping by more than a minute', over)
def at(t, u):
    a, e_, j = by.get(u // 16, (np.array([]),) * 3); i = np.searchsorted(a, t, 'right') - 1
    while i >= 0 and i > np.searchsorted(a, t, 'right') - 6:
        if e_[i] > t: return int(j[i])
        i -= 1
    return -1
A['job'] = [at(t, u) for t, u in zip(A.t, A.unit)]; A['nodes'] = np.where(A.job >= 0, J.nodes.values[A.job.values], 0.)
A.to_parquet(f'{OUT}/intrepid_alerts.parquet'); J[['job', 'a', 'e', 'nodes', 'units', 'LOCATION']].to_parquet(f'{OUT}/intrepid_jobs.parquet'); rows.to_parquet(f'{OUT}/intrepid_rows.parquet')
json.dump(dict(t0=t0, t1=t1, cut=cut, n_units=1280), open(f'{OUT}/intrepid_meta.json', 'w'))
print('candidates', A.rule.nunique(), 'warnings', len(A), 'with a job', round((A.job >= 0).mean(), 3), 'jobs', len(J), 'node-hours in the period', round(float((J.nodes * (np.minimum(J.e, t1) - np.maximum(J.a, t0)).clip(lower=0)).sum() / 3600)))
