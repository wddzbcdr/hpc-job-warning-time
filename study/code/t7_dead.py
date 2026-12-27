"""Theta, exploratory (after the frozen tests). Did the node really stop at the fatal machine check when the job record went on? Test with the job table only:
time from the end of the job to the next job start, on the failed node and on up to 30 other nodes of the same job. A dead node must stay without a job for longer."""
import numpy as np, pandas as pd
from numba import njit
J=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet').sort_values('a').reset_index(drop=True); F=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); Q=F[F.j>=0].copy(); rng=np.random.default_rng(0)
x=J.LOCATION.astype(str).str.split(',').explode(); q=x.str.partition('-'); lo=pd.to_numeric(q[0],errors='coerce'); hi=pd.to_numeric(q[2].where(q[1]=='-',q[0]),errors='coerce'); ok=(lo.notna()&hi.notna()).values; LO=lo.values[ok].astype('i8'); HI=hi.values[ok].astype('i8'); JX=x.index.values[ok].astype('i8'); A=J.a.values[JX]; print('intervals',len(LO),'jobs',len(J),'multi-aprun evidence is not in the table')
@njit
def nxt(n,t,A,LO,HI):
    i=np.searchsorted(A,t,'left')
    while i<len(A):
        if LO[i]<=n<=HI[i]: return A[i]
        i+=1
    return np.nan
R=[]
ID=dict(zip(J.COBALT_JOBID.values,J.index.values))
for r in Q.itertuples():
    j=ID[r.COBALT_JOBID]; m=JX==j; nodes=np.concatenate([np.arange(a,b+1) for a,b in zip(LO[m],HI[m])]); oth=nodes[nodes!=r.nid]; oth=rng.choice(oth,min(30,len(oth)),replace=False) if len(oth) else oth
    g=(nxt(r.nid,r.e-1,A,LO,HI)-r.e)/3600; go=np.array([(nxt(n,r.e-1,A,LO,HI)-r.e)/3600 for n in oth]); R.append((r.inc,r.ES,r.NODES_USED,g,np.nanmedian(go) if len(go) else np.nan,np.nanmean(go>=g) if len(go) else np.nan,(r.WALLTIME_SECONDS-(r.e-r.a))/60,r.run))
R=pd.DataFrame(R,columns='inc ES nodes gap gap_other share_other_longer left run'.split()); R['c']=pd.cut(R.ES,[-1e9,0,2,30,1e9],labels=['ended before','0-2 min','2-30 min','over 30 min'],right=False)
print(R.groupby('c',observed=True).agg(jobs=('ES','size'),nodes_med=('nodes','median'),one_node=('nodes',lambda v:(v==1).mean()),gap_failed_h=('gap','median'),gap_other_h=('gap_other','median'),failed_longest=('share_other_longer',lambda v:(v<=.1).mean()),over_6h=('gap',lambda v:(v>6).mean()),other_over_6h=('gap_other',lambda v:(v>6).mean()),run_med=('run','median'),left_med=('left','median'),at_limit=('left',lambda v:(v<=2).mean())).round(3).to_string()); R.to_parquet('/tmp/alcf/red/theta_dead.parquet')
D=pd.read_parquet('/tmp/alcf/red/theta_node.parquet'); BY={n:x.t.values for n,x in D[D.nid.isin(Q.nid)].groupby('nid')}; z=[]
for r in Q.itertuples():
    t=BY[r.nid]; b=t[(t>=r.S-86400)&(t<r.S-60)]
    if len(b)>=24: a=t[t>r.S+60]; z.append((r.ES,np.median(np.diff(b))/60,(a.min()-r.S)/60 if len(a) else np.nan))
z=pd.DataFrame(z,columns=['ES','usual_gap','silence']); print('nodes with 24 or more records in the day before',len(z)); print(z.round(1).sort_values('ES').to_string(index=False) if len(z)<40 else z.describe().round(1).to_string())
