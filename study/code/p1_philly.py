"""Addendum L: on a YARN cluster, how long after a server fell silent do its job attempts end?"""
import warnings, json, numpy as np, pandas as pd
from zoneinfo import ZoneInfo
warnings.simplefilter('ignore'); z=np.load('/tmp/ext/philly_cpu.npz'); A=z['A']; mach=z['machines']; t0=int(z['t0']); N,M=A.shape; V=np.isfinite(A); col={f'm{m}':i for i,m in enumerate(mach)}
d=json.load(open('/tmp/ext/philly/trace-data/cluster_job_log')); R=[(x['jobid'],x['status'],k,len(x['attempts']),t['start_time'],t['end_time'],q['ip'],len(t['detail'])) for x in d for k,t in enumerate(x['attempts']) for q in t['detail'] if t['start_time'] and t['start_time']!='None']
a=pd.DataFrame(R,columns='job st k natt s e ip nm'.split()); a['noend']=a.e.isna()|(a.e=='None'); f=lambda c: pd.to_datetime(c.where(c!='None'),errors='coerce').dt.tz_localize('UTC').astype('datetime64[ns, UTC]'); a['a']=f(a.s).astype('int64')/1e9; a['b']=f(a.e).astype('int64')/1e9; a.loc[a.b<0,'b']=np.nan; a.loc[a.a<0,'a']=np.nan; a['c']=a.ip.map(col); print('attempt-machine rows',len(a),'machine not in the readings',a.c.isna().sum(),'no end',int(a.noend.sum())); a=a.dropna(subset=['c','a']); a['c']=a.c.astype(int)
# time zone: step of the CPU use at the start of passed single-machine attempts of an hour or more
q=a[(a.st=='Pass')&(a.nm==1)&(a.b-a.a>=3600)]; q=q.sample(min(8000,len(q)),random_state=0)
def step(col_,off):
    k=((q[col_]/60).astype('i8')-t0+off*60).values; c=q.c.values; ok=(k>40)&(k<N-40); k,c=k[ok],c[ok]; g=lambda lo,hi: np.nanmean(np.stack([A[k+i,c] for i in range(lo,hi)]).astype('f4'),0); return float(np.nanmean(g(5,25)-g(-25,-5)))
print('offset h: step at start, step at end',{o:(round(step('a',o),2),round(step('b',o),2)) for o in (-8,-7,-1,0,1,7,8)})
share=V.mean(1); pop=np.median(V.sum(1)[V.sum(1)>0]); big=V.sum(1)<pop/2; print('machines',M,'median online',pop,'minutes with less than half online',int(big.sum()))
L=[]
for i in range(M):
    v=V[:,i]; k=np.flatnonzero(v)
    if len(k)<2: continue
    g=np.flatnonzero(np.diff(k)>15); L+=[(i,k[j],k[j+1]) for j in g]+([(i,k[-1],N)] if k[-1]<N-1440*3 else [])
L=pd.DataFrame(L,columns=['c','k','back']); L['fleet']=[big[min(k+1,N-1)] for k in L.k]; print('silences of more than 15 min',len(L),'of them collection gaps',int(L.fleet.sum())); L=L[~L.fleet].reset_index(drop=True); L['S']=(L.k+t0)*60.; L['out']=L.back-L.k
def attach(X):
    r=[]
    for c,g in X.groupby('c'):
        w=by.get(c)
        if w is None: continue
        for x in g.itertuples(): h=w[(w.a<x.S-120)&~(w.b<x.S-120)]; r+=[(x.Index,x.S,y.b,y.nm,y.job) for y in h.itertuples()]
    return pd.DataFrame(r,columns=['loss','S','b','nm','job'])
by={c:g for c,g in a.groupby('c')}; X=attach(L); print('attempts running at a loss',len(X),'without an end time',X.b.isna().sum(),'losses with an attempt',X.loss.nunique()); X=X.dropna(subset=['b']); X['lag']=(X.b-X.S)/60
o=np.argsort(L.S.values,kind='stable'); inc=np.empty(len(L),int); inc[o]=np.r_[0,np.cumsum(np.diff(L.S.values[o])>1800)]; X['inc']=inc[X.loss]
P=[]
bad={c:g.k.values for c,g in L.groupby('c')}
for s in [x for x in range(-7,8) if x]:
    Y=L[['c','k','S']].copy(); Y['k']=Y.k+s*1440; Y=Y[(Y.k>0)&(Y.k<N-1)]; Y=Y[V[Y.k.values,Y.c.values]]; Y=Y[[np.min(np.abs(bad[c]-k))>120 for c,k in zip(Y.c,Y.k)]]; Y['S']=(Y.k+t0)*60.; p=attach(Y); p['inc']=inc[p.loss]; P.append(p.dropna(subset=['b']))
P=pd.concat(P); P['lag']=(P.b-P.S)/60; T=np.arange(0,61); 
F=lambda D: np.stack([(D.lag<=t).groupby(D.inc).mean() for t in T],1); fr=F(X); ir=np.sort(X.inc.unique()); fp=pd.DataFrame(F(P),index=np.sort(P.inc.unique())).reindex(ir).values; k=np.arange(len(ir)); rng=np.random.default_rng(0)
def stat(i): r=fr[i].mean(0); p=np.nanmean(fp[i],0); e=r-p; return r[60],p[60],e[60],T[np.argmax(e>=.5*e[60])] if e[60]>0 else np.nan
v=stat(k); b=np.array([stat(rng.choice(k,len(k))) for _ in range(2000)]); q=np.nanquantile(b,[.025,.975],axis=0)
print('incidents',len(k),'ended within 60 min: %.3f (%.2f-%.2f), placebo %.3f (%.2f-%.2f), excess %.3f (%.2f-%.2f)'%tuple(y for j in range(3) for y in (v[j],*q[:,j]))); print('L2 median time of the excess, min: %s (%s-%s)'%(v[3],*q[:,3])); e=fr.mean(0)-np.nanmean(fp,0); print('excess by minute',np.round(e[[0,1,2,3,5,8,10,11,12,13,14,15,20,30,45,60]],3))
for n,g in (('one machine',X[X.nm==1]),('several machines',X[X.nm>1])):
    h=np.histogram(g.lag,[-3,0,1,2,5,8,10,11,12,13,15,20,30,60,1e9])[0]; print(n,len(g),'lag histogram [-3,0,1,2,5,8,10,11,12,13,15,20,30,60,inf]',h)
X.to_parquet('/tmp/ext/philly_lags.parquet'); L.to_parquet('/tmp/ext/philly_losses.parquet')
