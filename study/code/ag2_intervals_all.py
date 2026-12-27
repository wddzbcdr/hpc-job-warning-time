"""The best single checkpoint interval on Marconi100 before every test block, with all jobs that ended as NODE_FAIL instead of those whose failing node has labels.
The losses of the main analysis need a labelled node, because only such nodes can be warned. The schedule of the machine does not.
usage: ag2_intervals_all.py OUT.csv"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__))); from settings import *; import jobclock as jc
H = (4, 8, 12, 16, 24, 36, 48, 72, 96, np.inf); jobs = read('marconi100_jobs'); jobs = jobs[(jobs.e > jobs.a) & (jobs.nodes > 0)]; start = read('marconi100_blocks').set_index('block').start; out = []
led = pd.read_csv(__import__('os').path.dirname(__import__('os').path.abspath(__file__)) + '/../results/ledger/marconi100_node_fail_jobs.csv'); sec = lambda c: (pd.to_datetime(led[c], utc=True) - pd.Timestamp(0, tz='UTC')).dt.total_seconds()
every = pd.DataFrame(dict(S=sec('loss_used_utc'), a=sec('start_utc'), nodes=led.nodes, labelled=led.failing_node_labelled)); every = every[(every.S > every.a) & (every.nodes > 0)]
for scheme in ('partner', 'shared', 'local'):
    ck = cost('m100', .3, scheme)
    for name, q in (('all NODE_FAIL jobs', every), ('failing node with labels', every[every.labelled])):
        for block in range(153, 159):
            j, l = jobs[jobs.a < start[block]], q[q.S < start[block]]; total = []
            for h in H:
                used, spent, lost = jc.schedule_cost(j, l, ck, h * 60) if np.isfinite(h) else jc.schedule_cost(j, l, ck); total.append(100 * ((spent if np.isfinite(h) else 0) + lost) / used)
            out.append(dict(scheme=scheme, losses=name, block=block, jobs=len(l), best_hours=H[int(np.argmin(total))], **{f'cost_{h:g}h': x for h, x in zip(H, total)})); print(out[-1]['scheme'], name, block, len(l), out[-1]['best_hours'], flush=True)
first, last = jobs.a.min(), jobs.e.max(); cut = first + .6 * (last - first); used = (jobs[jobs.a >= cut].nodes * (jobs[jobs.a >= cut].e - jobs[jobs.a >= cut].a)).sum() / 3600
for name, q in (('all NODE_FAIL jobs', every), ('failing node with labels', every[every.labelled])): l = q[q.S >= cut]; out.append(dict(scheme='none', losses=name, block='last 40%', jobs=len(l), best_hours=np.nan, cost_infh=100 * ((l.S - l.a) * l.nodes).sum() / 3600 / used)); print(out[-1])
pd.DataFrame(out).to_csv(sys.argv[1], index=False)
