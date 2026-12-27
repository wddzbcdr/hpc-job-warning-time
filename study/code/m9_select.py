"""Mira, addendum C step 5 (P3). Rules: one WARN message id seen at least c times within 60 min on one node board. The first 60% of the period selects, the last 40% is scored once.
Node standard: share of node-board FATAL events (first in 24 h on that board) with an alert 15-90 min before. Job standard: interrupted jobs with an alert on the failing board 15-90 min before the loss, while the job ran."""
import numpy as np, pandas as pd, time
from numba import njit
z=np.load('/tmp/alcf/red/warn.npz'); t,b,m=z['t'],z['b'].astype('i8'),z['m'].astype('i8'); ft,fb=z['ft'],z['fb'].astype('i8'); msgs=z['msgs']; NB=len(z['boards']); bd={x:i for i,x in enumerate(z['boards'])}; T0=pd.Timestamp('2013-01-01')
t0=(pd.Timestamp('2013-04-09')-T0).total_seconds(); t1=(pd.Timestamp('2020-03-09')-T0).total_seconds(); cut=t0+.6*(t1-t0); print('split at',T0+pd.Timedelta(seconds=cut)); days=((cut-t0)/86400,(t1-cut)/86400)
j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); L=j.LOCATION_x if 'LOCATION_x' in j else j.LOCATION; j['S']=(j.t-T0).dt.total_seconds(); j['a']=(j.START_TIMESTAMP-T0).dt.total_seconds(); j['b']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False).map(bd).astype(int); j=j.reset_index(drop=True)
o=np.lexsort((ft,fb)); x,y=ft[o],fb[o]; keep=np.ones(len(x),bool); last={}
for i in range(len(x)):
    k=y[i]
    if k in last and x[i]-last[k]<86400: keep[i]=False; last[k]=x[i]
    else: last[k]=x[i]
FE=np.c_[x[keep],y[keep]]; FE=FE[(FE[:,0]>=t0)&(FE[:,0]<t1)]; print('board FATAL events (first in 24 h of quiet)',len(FE),'jobs',len(j),'train/test jobs',(j.S<cut).sum(),(j.S>=cut).sum())
@njit
def alerts(t,b,c,sil):
    n=len(t); out=np.zeros(n,np.bool_); lb=-1; q=-1e18
    for i in range(n):
        if b[i]!=lb: lb=b[i]; q=-1e18
        if i>=c-1 and b[i-c+1]==b[i] and t[i]-t[i-c+1]<=3600 and t[i]>=q: out[i]=True; q=t[i]+sil
    return out
@njit
def merged(ts,w):
    k=0; q=-1e18
    for x in ts:
        if x>=q: k+=1; q=x+w
    return k
def key(b,t): return b*1e10+t
def caught(at,ab,rt,rb,start=None):
    k=np.sort(key(ab,at)); lo=rt-5400 if start is None else np.maximum(rt-5400,start); hi=rt-900; return np.searchsorted(k,key(rb,hi),'right')>np.searchsorted(k,key(rb,np.minimum(lo,hi)),'left')
o=np.lexsort((t,b,m)); t,b,m=t[o],b[o],m[o]; st=np.searchsorted(m,np.arange(len(msgs)+1)); R=[]; AL={}
for q in range(len(msgs)):
    tt,bb=t[st[q]:st[q+1]],b[st[q]:st[q+1]]
    if len(tt)==0 or tt.min()>cut: continue
    for c in (1,3,10,30):
        k=alerts(tt,bb,c,3600.); a,ab=tt[k],bb[k]; s=(a>=t0)&(a<t1); a,ab=a[s],ab[s]
        if (a<cut).sum()==0: continue
        AL[(q,c)]=(a,ab); r=dict(msg=msgs[q],c=c,q=q)
        for nm,lo,hi,dd in (('tr',t0,cut,days[0]),('te',cut,t1,days[1])):
            u=(a>=lo)&(a<hi); r[nm+'_rate']=merged(np.sort(a[u]),3600.)/dd; f=FE[(FE[:,0]>=lo)&(FE[:,0]<hi)]; w=(j.S>=lo)&(j.S<hi); r[nm+'_node']=int(caught(a[u],ab[u],f[:,0],f[:,1]).sum()) if u.any() else 0; r[nm+'_job']=int(caught(a[u],ab[u],j.S[w].values,j.b[w].values,j.a[w].values).sum()) if u.any() else 0; r[nm+'_alerts']=int(u.sum())
        R.append(r)
R=pd.DataFrame(R); R.to_parquet('/tmp/alcf/red/rules.parquet'); nt=[int((FE[:,0]<cut).sum()),int((FE[:,0]>=cut).sum())]; print('rules',len(R),'board events train/test',nt); rng=np.random.default_rng(0); out=[]
for B in (.1,.25,.5,1,2,5):
    e=R[R.tr_rate<=B]
    for std in ('node','job'):
        x=e.sort_values(['tr_'+std,'tr_rate'],ascending=[False,True]).iloc[0]; a,ab=AL[(x.q,x.c)]; u=a>=cut; a,ab=a[u],ab[u]; w=j.S>=cut; J=j[w]; nul=[caught(a,rng.integers(0,NB,len(a)),J.S.values,J.b.values,J.a.values).sum() for _ in range(1000)] if len(a) else [0]
        out.append(dict(budget=B,chosen_by=std,msg=x.msg,c=x.c,train_rate=round(x.tr_rate,3),train_node=x.tr_node,train_job=x.tr_job,test_rate=round(x.te_rate,3),test_alerts=x.te_alerts,test_node=x.te_node,test_job=x.te_job,random95=np.quantile(nul,.95)))
O=pd.DataFrame(out); print(O.to_string(index=False)); O.to_parquet('/tmp/alcf/red/selection.parquet'); print('best possible on the test period, job standard, by budget',{B:(int(R[R.te_rate<=B].te_job.max())) for B in (.1,.25,.5,1,2,5)}); print(R.sort_values('tr_job',ascending=False).head(10).drop(columns='q').round(2).to_string(index=False))
