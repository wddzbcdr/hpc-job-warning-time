"""Addendum G repeated on Mira and Theta. Two synthetic predictors compete with the real rules: U warns 30 to 40 min before failures that hit a running job, I warns 30 to 40 min before failure events that hit no job. Same recall, precision 0.5 per notification.
Which one does each standard pick from the first 60% of the period, and how many job incidents does the pick protect in the last 40%? 'none' when hits do not exceed the 95% limit of the same number of random alerts.
usage: g11_control_alcf.py mira|theta [recalls, comma separated]"""
import sys, json, numpy as np, pandas as pd
from numba import njit
SYS=sys.argv[1]; RR=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else (.1,.2,.4,.8); rng=np.random.default_rng(int(100*RR[0])); BU=(.1,.25,.5,1,2,5); NR=30
if SYS=='mira':
    z=np.load('/tmp/alcf/red/warn.npz'); ft,fb=z['ft'].astype(float),z['fb'].astype('i8'); NB=len(z['boards']); bd={x:i for i,x in enumerate(z['boards'])}; T0=pd.Timestamp('2013-01-01'); t0=(pd.Timestamp('2013-04-09')-T0).total_seconds(); t1=(pd.Timestamp('2020-03-09')-T0).total_seconds()
    j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); Q=pd.DataFrame(dict(S=(j.t-T0).dt.total_seconds(),a=(j.START_TIMESTAMP-T0).dt.total_seconds(),b=j.LOCATION_x.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False).map(bd).astype(int))).sort_values('S').reset_index(drop=True); E=pd.DataFrame(dict(S=ft,b=fb)); RU=pd.read_parquet('/tmp/alcf/red/rules.parquet')
else:
    F=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); D=pd.read_parquet('/tmp/alcf/red/theta_node.parquet',columns=['t']); t0,t1=float(D.t.min()),float(D.t.max()); NB=4392; Q=F[(F.j>=0)&(F.S>F.a)].rename(columns={'nid':'b'})[['S','a','b']].sort_values('S').reset_index(drop=True); E=F.rename(columns={'nid':'b'})[['S','b']]; RU=pd.read_parquet('/tmp/alcf/red/theta_rules.parquet')
E=E[(E.S>=t0)&(E.S<t1)].sort_values(['b','S']); E=E[~(E.groupby('b').S.diff()<86400)].reset_index(drop=True); Q=Q[(Q.S>=t0)&(Q.S<t1)].reset_index(drop=True); Q['inc']=(Q.S.diff().fillna(1e9)>1800).cumsum(); cut=t0+.6*(t1-t0); days=((cut-t0)/86400,(t1-cut)/86400)
key=lambda b,t:np.asarray(b)*1e11+t
k=np.sort(key(Q.b.values,Q.S.values)); E['job']=np.searchsorted(k,key(E.b.values,E.S.values+3600),'right')>np.searchsorted(k,key(E.b.values,E.S.values-3600),'left'); print(SYS,'failure events',len(E),'that ended a job',int(E.job.sum()),'share',round(E.job.mean(),3),'| jobs',len(Q),'incidents',Q.inc.nunique(),'train/test incidents',Q[Q.S<cut].inc.nunique(),Q[Q.S>=cut].inc.nunique())
@njit
def merged(ts,w):
    k=0; q=-1e18
    for x in ts:
        if x>=q: k+=1; q=x+w
    return k
@njit
def lim95(p,K=400):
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
def caught(at,ab,rt,rb,start):
    k=np.sort(key(ab,at)); lo=np.maximum(rt-5400,start); hi=rt-900; g=hi>lo; r=np.searchsorted(k,key(rb,hi),'right')>np.searchsorted(k,key(rb,np.minimum(lo,hi)),'left'); s=np.sort(at); n=np.searchsorted(s,hi,'right')-np.searchsorted(s,np.minimum(lo,hi),'left'); return r&g,np.where(g,1-(1-1/NB)**n,0.)
NOJ=E[~E.job]
from scipy.stats import poisson
lim=lambda p: lim95(p) if len(p)<2000 else int(poisson.ppf(.95,p.sum()))  # Poisson limit when there are many small probabilities
def syn(kind,r):
    X=Q if kind=='U' else NOJ; m=rng.random(len(X))<r; t=X.S.values[m]-1800-rng.uniform(0,600,m.sum()); b=X.b.values[m]
    if kind=='U': g=t>X.a.values[m]; t,b=t[g],b[g]
    n=merged(np.sort(t),3600.); return np.r_[t,rng.uniform(t0,t1,n)],np.r_[b,rng.integers(0,NB,n)]
def score(t,b,lo,hi):
    u=(t>=lo)&(t<hi); t,b=t[u],b[u]; e=E[(E.S>=lo)&(E.S<hi)]; w=Q[(Q.S>=lo)&(Q.S<hi)]; he,pe=caught(t,b,e.S.values,e.b.values,np.full(len(e),-1e18)); hj,pj=caught(t,b,w.S.values,w.b.values,w.a.values); G=w.inc.values
    return dict(node=(int(he.sum()),lim(pe)),job=(int(hj.sum()),lim(pj)),inc=(len(set(G[hj])),None)),merged(np.sort(t),3600.)/((hi-lo)/86400)
out=[]
RU=RU.rename(columns=lambda c:c); 
for r in RR:
    for n in range(NR):
        for B in BU:
            C={}
            for kind in 'UI':
                t,b=syn(kind,r); rate=merged(np.sort(t[t<cut]),3600.)/days[0]
                if rate>B: g=rng.random(len(t))<B/rate; t,b=t[g],b[g]
                s,_=score(t,b,t0,cut); C[kind]=(s,t,b)
            real=RU[RU.tr_rate<=B]
            for std in ('node','job'):
                c=[(C[k][0][std][0],k) for k in 'UI' if C[k][0][std][0]>C[k][0][std][1]]
                if len(real) and 'tr_nodeL' in real: 
                    z=real[real['tr_'+std]>real[f'tr_{std}L']]; c+=[(int(z['tr_'+std].max()),'real')] if len(z) else []
                elif len(real): c+=[(int(real['tr_'+std].max()),'real')]
                p=max(c)[1] if c else 'none'; te=score(C[p][1],C[p][2],cut,t1)[0]['inc'][0] if p in C else np.nan; out.append((r,B,std,p,te))
O=pd.DataFrame(out,columns='r B std pick protected'.split()); O.to_parquet(f'/tmp/work/g11_{SYS}_{RR[0]}.parquet'); print(O.groupby(['std','r']).pick.value_counts(normalize=True).unstack(fill_value=0).round(2).to_string()); print(O.fillna(0).groupby(['std','r']).protected.mean().unstack().round(1).to_string()); print('by budget'); print(O[O.r==RR[-1]].groupby(['std','B']).pick.value_counts(normalize=True).unstack(fill_value=0).round(2).to_string())
