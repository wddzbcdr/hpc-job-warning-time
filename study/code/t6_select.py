"""Theta, addendum F, P3. Rules: one warning type seen in at least c separate minutes within 60 min on one node (silent 60 min afterwards). The first 60% of the period selects, the last 40% is scored once. "None" is chosen when the hits do not exceed the 95% limit of the same alerts on random nodes.
Node standard: node failures (first in 24 h on that node) with an alert 15 to 90 min before, job or not. Job standard: jobs whose node failed, alert 15 to 90 min before while the job ran."""
import numpy as np, pandas as pd, json
from numba import njit
D=pd.read_parquet('/tmp/alcf/red/theta_node.parquet'); h=json.load(open('/tmp/alcf/red/theta_shift.json'))['shift']; D['t']+=h*3600; F=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); NB=4392; Q=F[(F.j>=0)&(F.S>F.a)].reset_index(drop=True); F=F.sort_values(['nid','S']); E=F[~(F.groupby('nid').S.diff()<86400)]; W=D[D.fatal<2]; t0,t1=D.t.min(),D.t.max(); cut=t0+.6*(t1-t0); days=((cut-t0)/86400,(t1-cut)/86400); print('split at',pd.Timestamp(cut,unit='s'),'node failures train/test',int((E.S<cut).sum()),int((E.S>=cut).sum()),'jobs',int((Q.S<cut).sum()),int((Q.S>=cut).sum()),'incidents',Q[Q.S<cut].inc.nunique(),Q[Q.S>=cut].inc.nunique())
@njit
def alerts(t,b,c,sil):
    out=np.zeros(len(t),np.bool_); lb=-1; q=-1e18
    for i in range(len(t)):
        if b[i]!=lb: lb=b[i]; q=-1e18
        if i>=c-1 and b[i-c+1]==b[i] and t[i]-t[i-c+1]<=3600 and t[i]>=q: out[i]=True; q=t[i]+sil
    return out
@njit
def merged(ts,w):
    k=0; q=-1e18
    for x in ts:
        if x>=q: k+=1; q=x+w
    return k
@njit
def lim95(p,K=300):
    d=np.zeros(K+1); d[0]=1.; hi=0
    for x in p:
        hi=min(hi+1,K)
        for i in range(hi,0,-1): d[i]=d[i]*(1-x)+d[i-1]*x
        d[0]*=1-x
    c=0.
    for i in range(K+1):
        c+=d[i]
        if c>=.95: return i
    return K
key=lambda b,t:np.asarray(b)*1e11+t
def caught(at,ab,rt,rb,start):
    k=np.sort(key(ab,at)); lo=np.maximum(rt-5400,start); hi=rt-900; g=hi>lo; r=np.searchsorted(k,key(rb,hi),'right')>np.searchsorted(k,key(rb,np.minimum(lo,hi)),'left'); s=np.sort(at); n=np.searchsorted(s,hi,'right')-np.searchsorted(s,np.minimum(lo,hi),'left'); return r&g,np.where(g,1-(1-1/NB)**n,0.)
R=[]; AL={}; NO=np.full(len(E),-1e18)
for q,x in W.groupby('key',observed=True):
    x=x.sort_values(['nid','t']); t,b=x.t.values.astype(float),x.nid.values.astype('i8')
    if not len(t) or t.min()>cut: continue
    for c in (1,3,10,30):
        k=alerts(t,b,c,3600.); a,ab=t[k],b[k]
        if (a<cut).sum()==0: continue
        AL[q,c]=(a,ab); r=dict(key=q,c=c)
        for nm,lo,hi,dd in (('tr',t0,cut,days[0]),('te',cut,t1+1,days[1])):
            u=(a>=lo)&(a<hi); f=E[(E.S>=lo)&(E.S<hi)]; w=Q[(Q.S>=lo)&(Q.S<hi)]; hn,pn=caught(a[u],ab[u],f.S.values,f.nid.values,np.full(len(f),-1e18)); hj,pj=caught(a[u],ab[u],w.S.values,w.nid.values,w.a.values); r.update({nm+'_rate':merged(np.sort(a[u]),3600.)/dd,nm+'_alerts':int(u.sum()),nm+'_node':int(hn.sum()),nm+'_nodeL':int(lim95(pn)),nm+'_job':int(hj.sum()),nm+'_jobL':int(lim95(pj)),nm+'_inc':int(w.inc.values[hj].size and len(set(w.inc.values[hj])))})
        R.append(r)
R=pd.DataFrame(R); R.to_parquet('/tmp/alcf/red/theta_rules.parquet'); pd.set_option('display.width',230); pd.set_option('display.max_columns',40); print('rules',len(R)); out=[]
for B in (.1,.25,.5,1,2,5):
    e=R[R.tr_rate<=B]
    for std in ('node','job'):
        z=e[e['tr_'+std]>e[f'tr_{std}L']].sort_values(['tr_'+std,'tr_rate'],ascending=[False,True]); out.append(dict(budget=B,chosen_by=std,rule='none') if not len(z) else dict(budget=B,chosen_by=std,rule=z.iloc[0]['key'],**z.iloc[0][['c','tr_rate','tr_node','tr_nodeL','tr_job','tr_jobL','te_rate','te_alerts','te_node','te_nodeL','te_job','te_jobL','te_inc']].to_dict()))
O=pd.DataFrame(out); print(O.to_string(index=False)); O.to_parquet('/tmp/alcf/red/theta_selection.parquet'); print('best in hindsight, jobs in the test period, by budget',{B:int(R[R.te_rate<=B].te_job.max()) for B in (.1,.25,.5,1,2,5)}); print(R.sort_values('tr_job',ascending=False).head(12).round(2).to_string(index=False))
