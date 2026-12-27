"""Addendum E: how many jobs that a node failure ended had run long enough to use a warning of X minutes, and what a perfect warning could save. Job tables only; Marconi100 and Mira also with the loss time S instead of the recorded end."""
import numpy as np, pandas as pd, glob, json, sys, os
XS=(5,15,30,60); rng=np.random.default_rng(0); U={}
b=pd.read_parquet('/tmp/work/s3_base.parquet'); U['Marconi100, recorded end']=pd.DataFrame(dict(end=b.e,R=(b.e-b.a)/60,n=b.nraw)); r=b.S.where(b.S.notna(),b.e); U['Marconi100, last sign of life']=pd.DataFrame(dict(end=b.e,R=((r-b.a)/60).clip(lower=0),n=b.nraw))
j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); s=lambda x:(x-pd.Timestamp('1970-01-01')).dt.total_seconds(); U['Mira, recorded end']=pd.DataFrame(dict(end=s(j.END_TIMESTAMP),R=(s(j.END_TIMESTAMP)-s(j.START_TIMESTAMP))/60,n=j.NODES_USED)); U['Mira, first fatal event']=pd.DataFrame(dict(end=s(j.END_TIMESTAMP),R=((s(j.t)-s(j.START_TIMESTAMP))/60).clip(lower=0),n=j.NODES_USED))
d=pd.read_csv('/tmp/acme/seren/trace_seren.csv',low_memory=False); d=d[(d.state=='NODE_FAIL')&d.start_time.notna()]; a,e=(pd.to_datetime(d[c],utc=True).dt.tz_localize(None) for c in ('start_time','end_time')); U['Seren']=pd.DataFrame(dict(end=s(e),R=(s(e)-s(a))/60,n=d.node_num))
d=pd.read_csv('/tmp/dl/sc/slurm-log.csv',low_memory=False); d=d[(d.state==7)&(d.time_start>0)]; U['MIT Supercloud']=pd.DataFrame(dict(end=d.time_end,R=(d.time_end-d.time_start)/60,n=d.nodes_alloc))
d=pd.concat([pd.read_parquet(f) for f in glob.glob('/tmp/dl/lisa/s/part-*')]); d=d[d.state=='NODE_FAIL']; a,e=pd.to_datetime(d.start_date),pd.to_datetime(d.end_date); U['Lisa']=pd.DataFrame(dict(end=s(e),R=(s(e)-s(a))/60,n=d.numnodes))
d=pd.read_parquet('/tmp/dl/adastra/meta.parquet'); d=d[d.job_state=='NODE_FAIL']; U['Adastra']=pd.DataFrame(dict(end=s(d.end_time),R=(s(d.end_time)-s(d.start_time))/60,n=d.num_nodes_alloc))
if os.path.exists('/tmp/dl/in2p3/nf.tsv'):
    d=pd.read_csv('/tmp/dl/in2p3/nf.tsv',sep='\t',header=None,names='jobid state account user partition submit eligible start end timelimit elapsed allocmem maxrss alloccpus totalcpu allocgpus started maxdiskwrite nsteps el9 hostnames'.split(),na_values='NULL'); d=d[(d.started==1)&d.start.notna()&d.end.notna()]; U['CC-IN2P3 (loss in core-hours)']=pd.DataFrame(dict(end=d.end,R=(d.end-d.start)/60,n=d.alloccpus))
out=[]
for k,q in U.items():
    q=q[q.R.notna()&(q.R>=0)].astype(float).sort_values('end').reset_index(drop=True); q['inc']=(q.end.diff()>1800).cumsum(); q['n']=q.n.clip(lower=1); w=q.n*q.R/60; I=q.inc.values; o=dict(system=k,jobs=len(q),incidents=q.inc.nunique(),median_R=q.R.median(),nodehours=w.sum(),top_inc_jobs=q.groupby('inc').size().max()/len(q),top_inc_loss=w.groupby(q.inc).sum().max()/w.sum())
    G=[np.flatnonzero(I==i) for i in range(I.max()+1)]; bt=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]) for _ in range(500 if len(q)>5000 else 2000)]
    for x in XS:
        c=(q.R>=x).values; f=q.assign(c=c).groupby('inc').c.mean().values; o[f'jobs>={x}']=c.mean(); o[f'inc>={x}']=f.mean(); o[f'inc>={x}_ci']=tuple(np.round(np.quantile([f[rng.integers(0,len(f),len(f))].mean() for _ in range(2000)],[.025,.975]),3))
        for ck,L in (('none',q.R.values),('hourly',(q.R%60).values)):
            sv=(q.n*np.clip(L-x,0,None)).values; tot=(q.n*L).values; o[f'save{x}_{ck}']=sv.sum()/tot.sum(); 
            if x==15: o[f'save{x}_{ck}_ci']=tuple(np.round(np.quantile([sv[i].sum()/tot[i].sum() for i in bt],[.025,.975]),3))
        if x==5: o['loss_left_hourly']=(q.n*(q.R%60)).sum()/(q.n*q.R).sum()
    out.append(o)
O=pd.DataFrame(out); O.to_parquet('/tmp/work/e3_ceiling.parquet'); pd.set_option('display.width',260); pd.set_option('display.max_columns',50)
print(O[['system','jobs','incidents','median_R','nodehours','top_inc_jobs','top_inc_loss']].round(2).to_string()); print(O[['system']+[f'jobs>={x}' for x in XS]+[f'inc>={x}' for x in XS]+['inc>=15_ci']].round(2).to_string()); print(O[['system']+[f'save{x}_none' for x in XS]+['save15_none_ci','loss_left_hourly']+[f'save{x}_hourly' for x in XS]+['save15_hourly_ci']].round(3).to_string())
