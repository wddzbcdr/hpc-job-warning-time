"""Addendum V, shared parts: changes of a job-host pair relative to its own past, the training table, the fits and the comparison 'when' against 'same age'."""
import numpy as np, pandas as pd
from numba import njit
H0,H1,B0,B1=15.,90.,180.,1440.   # minutes before the loss: rows to be recognised, rows to compare with
KIND=('dev','z','d30','d60','d120','rough')
@njit(cache=True)
def changes(X,t,st,en,floor,lag,far):
    """for every row and series: value minus the mean of the pair's earlier rows; the same divided by their SD plus a floor; differences to 1, 2 and 4 rows before; SD of the last 4 rows minus SD of the earlier rows"""
    n,m=X.shape; F=np.full((n,6*m),np.nan,np.float32)
    for s in range(len(st)):
        for c in range(m):
            k=0; a=0.; b=0.
            for i in range(st[s],en[s]):
                x=X[i,c]
                if x==x:
                    if k>=3:
                        mu=a/k; sd=np.sqrt(max(b/k-mu*mu,0.)); F[i,c]=x-mu; F[i,m+c]=(x-mu)/(sd+floor[c])
                        q=0; u=0.; v=0.
                        for j in range(max(st[s],i-3),i+1):
                            y=X[j,c]
                            if y==y and t[i]-t[j]<=far[2]: q+=1; u+=y; v+=y*y
                        if q>=3: F[i,5*m+c]=np.sqrt(max(v/q-(u/q)**2,0.))-sd
                    for g in range(3):
                        j=i-lag[g]
                        if j>=st[s] and t[i]-t[j]<=far[g]: F[i,(2+g)*m+c]=x-X[j,c]
                    k+=1; a+=x; b+=x*x
    return F
def table(A,key,st,en,t,code=lambda A:A.unit.values.astype('i8')*10**9+A.job.values):
    """rows of every pair inside the two windows: pair number, row number, hazard row or not"""
    j=np.searchsorted(key,code(A)); j=np.minimum(j,len(key)-1); ok=key[j]==code(A); P,R,Hz=[],[],[]
    for p,q,a,S in zip(A.pid.values[ok],j[ok],A.a.values[ok],A.S.values[ok]):
        i=np.arange(st[q],en[q]); x=(S-t[i])/60; i=i[(t[i]>=a)&(((x>=H0)&(x<=H1))|((x>=B0)&(x<=B1)))]
        if len(i): P.append(np.full(len(i),p)); R.append(i); Hz.append((S-t[i])/60<=H1)
    W=pd.DataFrame(dict(pid=np.concatenate(P),row=np.concatenate(R),hz=np.concatenate(Hz))); g=W.groupby('pid').hz.agg(['sum','size']); good=g.index[(g['sum']>0)&(g['size']-g['sum']>=2)]; return W[W.pid.isin(good)].reset_index(drop=True)
def weights(W,A,seed):
    """training rows: hazard rows of the cases (total weight 1), earlier rows of the cases (0.5), hazard rows of a third of the controls (0.5); incidents, then pairs, then rows count equally"""
    m=A.set_index('pid'); ctl=m.kind.str.endswith('_ctl').reindex(W.pid).values; third=(m.groupby(['kind','id']).cumcount()%3==seed).reindex(W.pid).values; keep=np.where(ctl,W.hz.values&third,True); V=W[keep].copy(); V['cell']=np.where(ctl[keep],2,np.where(V.hz,0,1)); V['inc']=m.inc.reindex(V.pid).values; V['w']=1.
    V['w']/=V.groupby(['cell','pid']).w.transform('sum'); V['w']/=V.groupby(['cell','inc']).w.transform('sum'); V['w']*=V.cell.map({0:1.,1:.5,2:.5})/V.groupby('cell').w.transform('sum'); V['w']*=len(V)/V.w.sum(); V['y']=V.cell==0; return V
def tree(X,V,seed):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    return HGB(learning_rate=.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.,early_stopping=False,random_state=seed).fit(X[V.row.values],V.y.values,sample_weight=V.w.values)
def when(W,s):
    """per pair: share of its earlier rows with a lower score (ties half), averaged over its hazard rows"""
    x=W[['pid','hz']].assign(s=np.asarray(s,float)); a,b=x[x.hz],x[~x.hz]; m=a[['pid','s']].merge(b[['pid','s']],on='pid',suffixes=('','_b')); return ((m.s_b<m.s)+.5*(m.s_b==m.s)).groupby(m.pid).mean()
def compare(w,A):
    """per case with both values: when, same age, incident"""
    m=A.set_index('pid'); q=m.loc[w.index]; c=q.kind.str.endswith('_ctl').values; a=w[c].groupby(q.id[c].values).mean(); o=pd.DataFrame(dict(when=w[~c].values,id=q.id[~c].values,inc=q.inc[~c].values)); o['age']=a.reindex(o.id).values; return o.dropna()
def ci(v,rng,n=2000):
    v=np.asarray(v,float); b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(n)]; return v.mean(),*np.quantile(b,[.025,.975])
def summary(L,rng):
    """list of comparisons (one per seed) -> means over incidents, averaged over the seeds, with bootstrap intervals"""
    g=pd.concat([x.assign(d=x.when-x.age).groupby('inc')[['when','age','d']].mean().reset_index() for x in L]).groupby('inc').mean(); o=dict(incidents=len(g),cases=len(L[0]))
    for k in ('when','age','d'): o[k],o[k+'_lo'],o[k+'_hi']=ci(g[k],rng)
    return o,g
