"""Theta: second gate. For every rule that passes the family limit in the training period: node-hours saved (jobs protected, nodes x time from job start to the alert) minus the cost of one C-minute checkpoint by the job that holds the node at every alert (one checkpoint per job and hour)."""
import numpy as np, pandas as pd, contextlib, io; from scipy.stats import poisson; from numba import njit as nj
with contextlib.redirect_stdout(io.StringIO()):
    s=open('/tmp/work/code/t6_select.py').read(); exec(s[:s.index("R=pd.DataFrame(R); R.to_parquet")]); R=pd.DataFrame(R)
J=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet').sort_values('a').reset_index(drop=True); x=J.LOCATION.astype(str).str.split(',').explode(); q=x.str.partition('-'); lo_=pd.to_numeric(q[0],errors='coerce'); hi_=pd.to_numeric(q[2].where(q[1]=='-',q[0]),errors='coerce'); ok=(lo_.notna()&hi_.notna()).values; LO=lo_.values[ok].astype('i8'); HI=hi_.values[ok].astype('i8'); JX=x.index.values[ok].astype('i8'); A=J.a.values[JX]; EN=J.e.values[JX]
@nj
def holder(n,t,A,EN,LO,HI,back):
    i=np.searchsorted(A,t,'right')-1; k=0
    while i>=0 and A[i]>=t-back:
        if LO[i]<=n<=HI[i] and EN[i]>t: return i
        i-=1
    return -1
cutd=R[(R.tr_rate<=5)].reset_index(drop=True); K=len(cutd); out=[]; NQ=Q.NODES_USED.values
for r in cutd.itertuples():
    a,ab=AL[(r.key,r.c)]
    if r.tr_job==0: continue
    for nm,l,h in (('train',t0,cut),('test',cut,t1+1)):
        u=(a>=l)&(a<h); at,abb=a[u],ab[u]; w=((Q.S>=l)&(Q.S<h)).values; hj,pj=caught(at,abb,Q.S.values[w],Q.nid.values[w],Q.a.values[w]); W=Q[w][hj]; sv=0.
        for z in W.itertuples():
            t=at[(abb==z.nid)&(at>=max(z.S-5400,z.a))&(at<=z.S-900)].min(); sv+=z.NODES_USED*(t-z.a)/3600
        ix=[holder(n,t,A,EN,LO,HI,3*86400.) for n,t in zip(abb,at)]; f_=pd.DataFrame([(JX[i],t_) for i,t_ in zip(ix,at) if i>=0],columns=['j','t']).sort_values(['j','t']); f_=f_[(f_.groupby('j').t.diff().fillna(1e9)>3600)]; nn=J.NODES_USED.values[f_.j.values].sum(); out.append(dict(rule=f'{r.key} c={r.c}',period=nm,rate=round(u.sum() and merged(np.sort(at),3600.)/((h-l)/86400),3),alerts=int(u.sum()),with_job=int(sum(i>=0 for i in ix)),actions=len(f_),protected=int(hj.sum()),p=poisson.sf(hj.sum()-1,pj.sum()) if nm=='train' else np.nan,saved=round(sv),cost5=round(nn*5/60),net5=round(sv-nn*5/60),net1=round(sv-nn/60)))
print('rules within the budget',K); print(pd.DataFrame(out).to_string(index=False))
