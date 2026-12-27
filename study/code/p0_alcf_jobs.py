"""Addendum P, step 0: one job number for alerts, losses and jobs on Mira or Theta, and the number of units every job holds.
usage: p0_alcf_jobs.py mira|theta"""
import sys, json, numpy as np, pandas as pd, contextlib, io
SYS=sys.argv[1]; O='/tmp/work/anyunit/'; D='/tmp/work/'; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); JB=pd.read_parquet(f'{D}x2_{SYS}_jobs.parquet').reset_index(drop=True)
def load(): return pd.read_parquet(f'{D}x2_{SYS}_losses.parquet').sort_values('S').drop_duplicates(['a','E','nodes'],ignore_index=True),pd.read_parquet(f'{D}x2_{SYS}_alerts.parquet')
if SYS=='mira':
    with contextlib.redirect_stdout(io.StringIO()):
        s=open(D+'code/m11_value.py').read(); exec(s[:s.index('@njit')])
        s=open(D+'code/g14_gate_mira.py').read(); i=s.index('@njit'); from numba import njit; exec(s[i:s.index('def actions(')])
    L,A=load(); assert len(J)==len(JB) and np.allclose(J.a.values,JB.a.values) and np.allclose(J.NODES_USED.values,JB.nodes.values)
    JB['units']=np.array([16*len(U[l]) for l in J.LOCATION]); key=pd.Series(np.arange(len(JB)),index=pd.MultiIndex.from_frame(JB[['a','e','nodes']])); q=A[['t','unit']].drop_duplicates().reset_index(drop=True); w=which(b2m[q.unit.values],q.t.values.astype(float),ps,K); g=w>=0
    q['jobid']=-1; q.loc[g,'jobid']=key.reindex(pd.MultiIndex.from_arrays([K[w[g],1],K[w[g],2],K[w[g],3]])).values.astype(int); A=A.merge(q,on=['t','unit'],how='left'); assert ((A.job>=0)==(A.jobid>=0)).all(); L['job']=key.reindex(pd.MultiIndex.from_frame(L[['a','E','nodes']])).values
else:
    with contextlib.redirect_stdout(io.StringIO()):
        s=open(D+'code/g13_gate_theta.py').read(); i=s.index("J=pd.read_parquet('/tmp/alcf"); from numba import njit as nj; exec(s[i:s.index("cutd=R[")])
    AS=J.a.values[JX]; L,A=load(); assert len(J)==len(JB) and np.allclose(J.a.values,JB.a.values); JB['units']=JB.nodes.astype(int); A['jobid']=A.job; g=A.job>=0; assert (JB.nodes.values[A.job[g]]==A.nodes[g]).all()
    ix=np.array([holder(int(n),float(t)-1,AS,EN,LO,HI,3*86400.) for n,t in zip(L.unit,L.S)]); L['job']=np.where(ix>=0,JX[ix],-1); bad=(ix<0)|(JB.nodes.values[L.job.values]!=L.nodes.values)|(np.abs(JB.a.values[L.job.values]-L.a.values)>1); print('losses whose holder differs',int(bad.sum()))
    k=pd.Series(np.arange(len(JB)),index=pd.MultiIndex.from_frame(JB[['a','e','nodes']])); k=k[~k.index.duplicated()]
    for r in np.flatnonzero(bad): L.loc[r,'job']=k.get((L.a[r],L.E[r],L.nodes[r]),-1)
print('losses without a job',int((L.job.isna()|(L.job<0)).sum()),'of',len(L)); L=L[L.job.notna()&(L.job>=0)].copy(); L['job']=L.job.astype(int); L['units']=JB.units.values[L.job.values]; assert np.allclose(JB.nodes.values[L.job.values],L.nodes.values)
A=A.drop(columns='job').rename(columns={'jobid':'job'}); A['job']=A.job.astype(int); A.to_parquet(f'{O}{SYS}_alerts.parquet'); L.to_parquet(f'{O}{SYS}_losses.parquet'); JB.to_parquet(f'{O}{SYS}_jobs.parquet')
print(SYS,'alerts',len(A),'with a job',round((A.job>=0).mean(),3),'units per lost job, quantiles',L.units.quantile([.1,.5,.9]).tolist(),'share of units held by a lost job, mean',round((L.units/meta['n_units']).mean(),3))
