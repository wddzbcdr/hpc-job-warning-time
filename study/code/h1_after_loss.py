"""Exploratory: how long do interrupted jobs keep their nodes after the loss, compared with the work lost before it? Upper bound: a job may use the time for other tasks.
Node-hours between the loss S and the recorded end E, by incident; share of jobs that ran to their time limit; share of all node-hours used."""
import numpy as np, pandas as pd, sys; sys.path.insert(0,'/tmp/tk2'); import jobclock as jc
T='/tmp/work/tables/'; rng=np.random.default_rng(0); D={}
b=pd.read_parquet('/tmp/work/s3_base.parquet'); b=b[b.S.notna()&(b.cause=='silent node')]; D['m100']=pd.DataFrame(dict(S=b.S,a=b.a.astype(float),E=b.e.astype(float),nodes=b.n,inc=b.inc)); mj=pd.read_parquet(T+'marconi100_jobs.parquet')
used={'m100':((mj.e-mj.a)*mj.nodes).sum()/3600}
for s,f,c in (('mira','/tmp/alcf/red/jobs.parquet',None),('theta','/tmp/alcf/red/theta_jobs.parquet',None)):
    d=pd.read_parquet(f'{T}{s}_losses.parquet').sort_values('S'); d['inc']=jc.incidents(d.S.values); j=pd.read_parquet(f'{T}{s}_jobs.parquet'); used[s]=((j.e-j.a)*j.nodes).sum()/3600
    r=pd.read_parquet(f)
    if s=='mira': r=r.rename(columns={'WALLTIME_SECONDS':'req'}); r['a']=pd.to_datetime(r.START_TIMESTAMP).astype('int64')/1e9 if 'a' not in r else r.a; 
    else: r=r.rename(columns={'WALLTIME_SECONDS':'req'})
    print(s,list(r.columns)[:14]); D[s]=(d,r)
for s in ('mira','theta'):
    d,r=D[s]; r=r[['a','req','NODES_USED']].dropna(); r['ka']=r.a.round().astype('int64'); d=d.copy(); d['ka']=d.a.round().astype('int64'); m=d.merge(r[['ka','req','NODES_USED']],left_on=['ka','nodes'],right_on=['ka','NODES_USED'],how='left').drop_duplicates('job'); print(s,'matched to a request',m.req.notna().mean().round(3)); D[s]=m
for s,d in D.items():
    d=d.copy(); d['before']=np.maximum(d.S-d.a,0)/3600*d.nodes; d['after']=np.maximum(d.E-np.maximum(d.S,d.a),0)/3600*d.nodes; g=d.groupby('inc')[['before','after']].sum().values; ix=rng.integers(0,len(g),(4000,len(g))); r=g[ix].sum(1); q=np.quantile(r[:,1]/r[:,0],[.025,.975])
    lag=(d.E-d.S)/60; print(f"{s}: jobs {len(d)}, before {d.before.sum():,.0f}, after {d.after.sum():,.0f} node-hours, ratio {d.after.sum()/d.before.sum():.2f} ({q[0]:.2f}-{q[1]:.2f}); of all node-hours used: before {100*d.before.sum()/used[s]:.2f}%, after {100*d.after.sum()/used[s]:.2f}%")
    for x in (15,60): print(f"   jobs that kept their nodes more than {x} min: {100*(lag>x).mean():.0f}% of jobs, {100*d.after[lag>x].sum()/d.after.sum():.0f}% of the time after the loss")
    if 'req' in d:
        lim=(d.E-d.a)>=d.req-120; print(f"   ran to their limit: {100*lim.mean():.0f}% of jobs, {100*d.after[lim].sum()/d.after.sum():.0f}% of the time after the loss; requested time left at the loss (median h) {((d.a+d.req-d.S)/3600).median():.1f}")
    top=np.sort(g[:,1])[::-1]; print('   top 10 incidents hold',round(100*top[:10].sum()/top.sum()),'% of the time after the loss')
