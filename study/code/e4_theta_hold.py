"""Addendum E table for Theta, and, for the three systems with a loss time S: node-hours a job kept holding after one of its nodes had stopped (recorded end minus S), next to the node-hours it had used before."""
import numpy as np, pandas as pd, re
src=open('/tmp/work/code/e3_ceiling.py').read(); body=src[src.index('out=[]'):]; XS=(5,15,30,60); rng=np.random.default_rng(0); U={}
TH=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); TH=TH[(TH.j>=0)].drop_duplicates('COBALT_JOBID'); q=TH; U['Theta, fatal machine check']=pd.DataFrame(dict(end=q.S,R=(q.S-q.a)/60,n=q.NODES_USED)); U['Theta, recorded end']=pd.DataFrame(dict(end=q.S,R=(q.e-q.a)/60,n=q.NODES_USED))
exec(body.replace("O.to_parquet('/tmp/work/e3_ceiling.parquet')","O.to_parquet('/tmp/work/e4_theta_ceiling.parquet')"))
s=lambda x:(x-pd.Timestamp('1970-01-01')).dt.total_seconds(); b=pd.read_parquet('/tmp/work/s3_base.parquet'); b=b[b.S.notna()]; j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet')
H={'Marconi100':pd.DataFrame(dict(S=b.S,a=b.a,e=b.e,n=b.nraw)),'Mira':pd.DataFrame(dict(S=s(j.t),a=s(j.START_TIMESTAMP),e=s(j.END_TIMESTAMP),n=j.NODES_USED)),'Theta':pd.DataFrame(dict(S=TH.S,a=TH.a,e=TH.e,n=TH.NODES_USED))}
for k,h in H.items():
    h=h.astype(float).sort_values('S').reset_index(drop=True); h['inc']=(h.S.diff()>1800).cumsum(); hold=h.n*(h.e-h.S).clip(lower=0)/3600; used=h.n*(h.S-h.a).clip(lower=0)/3600; G=[np.asarray(ix) for ix in h.groupby('inc').indices.values()]; bt=[(lambda i:hold.values[i].sum()/used.values[i].sum())(np.concatenate([G[g] for g in rng.integers(0,len(G),len(G))])) for _ in range(1000)]
    print(k,'jobs',len(h),'incidents',len(G),'held after the loss, node-hours',int(hold.sum()),'used before',int(used.sum()),'ratio',round(hold.sum()/used.sum(),3),np.quantile(bt,[.025,.975]).round(3),'| E-S min by incident',h.assign(d=(h.e-h.S)/60).groupby('inc').d.median().quantile([.1,.25,.5,.75,.9]).round(1).to_dict(),'| over 30 min',round(((h.e-h.S)>1800).mean(),3))
