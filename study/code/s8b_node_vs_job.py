"""The same alerts counted two ways at minimum leads of 5, 15, 30, 60 minutes (Marconi100, test blocks, thresholds from earlier data):
node view: label changes (node events, job or not), lead to the label; job view: jobs on which a node was lost (NODE_FAIL incidents), lead to the loss, warning on the failing node or on any node of the job, job running."""
import sys, numpy as np, pandas as pd; sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
T='/tmp/work/tables/marconi100_'; ev=pd.read_parquet(T+'events.parquet').rename(columns={'t':'S'}); ev=ev[(ev.m>0)&(ev.block>=153)].copy(); ev['a']=0.; ev['nodes']=1; ev['inc']=jc.incidents(ev.S.values)
job=pd.read_parquet(T+'losses.parquet'); job=job[(job.m>0)&(job.block>=153)].copy()   # inc: recorded ends at most 30 minutes apart
blocks=pd.read_parquet(T+'blocks.parquet').set_index('block'); N=int(round(blocks.units.mean()))
print('label events',len(ev),'moments',ev.inc.nunique(),'of which hit a job',ev.job.sum(),'| job losses',len(job),'incidents',job.inc.nunique()); R=[]
for s in (0,1,2):
    A=pd.read_parquet(f'{T}alerts_seed{s}.parquet'); A=A[A.part=='t']; at=pd.read_parquet(f'{T}alert_jobs_seed{s}.parquet')
    for (m,bud),g in A.groupby(['set','budget']):
        g=g[['unit','t']].drop_duplicates(); aj=at.merge(g,on=['unit','t'])[['t','job','nodes']]
        for lead in (5,15,30,60):
            w=jc.Window(late=lead); hit,p=jc.caught(g,ev,N,w,need_job=False); hi=pd.Series(hit).groupby(ev.inc.values).any().sum(); e=jc.evidence(g,job,N,w); e2=jc.evidence(g,job,N,w,aj)
            R.append(dict(seed=s,model=m,budget=bud,lead=lead,alerts=len(g),node_hits=int(hit.sum()),node_exp=p.sum(),node_n=len(ev),moments=int(hi),moments_n=ev.inc.nunique(),job_hits=e['hits'],job_exp=e['expected'],any_hits=e2['hits'],any_exp=e2['expected'],job_n=job.inc.nunique()))
R=pd.DataFrame(R); R.to_csv('/tmp/work/new/views/s8b_node_vs_job.csv',index=False)
M=R.groupby(['budget','model','lead'])[['alerts','node_hits','node_exp','moments','job_hits','job_exp','any_hits','any_exp']].mean().round(1).reset_index(); print(M[M.budget.isin([1,5])].to_string(index=False))
