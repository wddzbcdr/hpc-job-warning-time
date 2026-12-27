"""Theta, addendum F, P1. Node failures = uncorrected machine-check errors with corrupt processor context (UC=1, PCC=1); which job held the node, and how long after the failure does its record end? No exit code is used."""
import pandas as pd, numpy as np
D=pd.read_parquet('/tmp/alcf/red/theta_node.parquet'); J=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet'); rng=np.random.default_rng(0)
def nids(s):
    o=set()
    for x in str(s).split(','):
        a=x.split('-')
        if a[0].isdigit() and a[-1].isdigit(): o.update(range(int(a[0]),int(a[-1])+1))
    return o
# time zone: records that carry a job id must fall inside that job
s=D[D.job.notna()].drop_duplicates(['nid','job']); s=s.sample(min(40000,len(s)),random_state=0).merge(J[['COBALT_JOBID','a','e']],left_on='job',right_on='COBALT_JOBID'); r={h:round(((s.t+h*3600>=s.a-5)&(s.t+h*3600<=s.e+5)).mean(),4) for h in (-8,-7,-6,-5,-1,0,1,5,6,7,8)}; h=max(r,key=r.get); import json; json.dump(dict(shift=h,table={str(k):float(v) for k,v in r.items()}),open('/tmp/alcf/red/theta_shift.json','w')); print('records inside their job by hour shift',r,'-> shift',h)
F=D[D.fatal==2].copy(); F['S']=F.t+h*3600; F['gap']=F.groupby('nid').S.diff(); F=F[~(F.gap<3600)]; print('node failures',len(F),'nodes',F.nid.nunique(),pd.to_datetime(F.S.min(),unit='s'),pd.to_datetime(F.S.max(),unit='s'),'codes',F.key.astype(str).value_counts().to_dict()); print('log minus event time, s',(F.log-F.t).describe().round(1).to_dict())
a,e=J.a.values,J.e.values; R=[]
for x in F.itertuples():
    k=np.flatnonzero((a<x.S)&(e>=x.S-600)); hit=[i for i in k if x.nid in nids(J.LOCATION[i])]; how='node list'
    if not hit and x.job==x.job:
        hit=[i for i in k if J.COBALT_JOBID[i]==x.job and J.cut[i]]; how='job id, list cut'
    i=max(hit,key=lambda q:a[q]) if hit else -1; R.append((x.Index,x.nid,x.S,x.log+h*3600,str(x.key),x.job,i,len(hit),how if hit else 'no job'))
R=pd.DataFrame(R,columns='ix nid S log key jobfield j nh how'.split()).sort_values('S').reset_index(drop=True); R['inc']=(R.S.diff().fillna(1e9)>1800).cumsum(); k=R.j>=0; print(R.how.value_counts().to_dict(),'job field agrees',round((R[k&R.jobfield.notna()].jobfield.values==J.COBALT_JOBID.values[R[k&R.jobfield.notna()].j]).mean(),3))
for c in ('COBALT_JOBID','a','e','NODES_USED','WALLTIME_SECONDS','EXIT_STATUS','cut'): R[c]=np.nan; R.loc[k,c]=J[c].values[R.j[k]].astype(float)
R['ES']=(R.e-R.S)/60; R['run']=(R.S-R.a)/60; R.to_parquet('/tmp/alcf/red/theta_fail.parquet'); q=R[k]; g=q.groupby('inc').ES.median(); bt=[np.median(rng.choice(g.values,len(g))) for _ in range(2000)]
print('incidents',R.inc.nunique(),'with a job',q.inc.nunique(),'jobs',q.COBALT_JOBID.nunique()); print('P1: median E-S by incident, min',round(g.median(),2),'95%',np.quantile(bt,[.025,.975]).round(2),'quantiles',g.quantile([.05,.1,.25,.5,.75,.9,.95]).round(2).to_dict())
print('share E-S <0',round((q.ES<0).mean(),3),'0-2',round(((q.ES>=0)&(q.ES<2)).mean(),3),'2-5',round(((q.ES>=2)&(q.ES<5)).mean(),3),'5-30',round(((q.ES>=5)&(q.ES<=30)).mean(),3),'>30',round((q.ES>30).mean(),3)); print('run before S, min',q.run.describe(percentiles=[.1,.25,.5,.75,.9]).round(1).to_dict())
