"""Exploratory: is the weak effect of time on Theta (addendum N) tied to the loss? The comparison 'when' minus 'same age' of n1_who_when.py for the real loss and for losses pretended 1 to 6 h earlier,
same pairs, same controls, existing scores. usage: z10_placebo_scores.py mira|theta"""
import sys, json, numpy as np, pandas as pd; sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SYS=sys.argv[1]; rng=np.random.default_rng(0); H0,H1,B0,B1=15,90,180,1440; D='/tmp/work/'; P=f'{D}learn/{SYS}_'; SH=(0,2,4,6)
z=np.load(P+'in.npz'); base,jat,holder,jn,ja,je,jw=float(z['base']),z['jat'],z['holder'],z['jn'],z['ja'],z['je'],z['jw']; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); T0,T1=meta['t0']-base,meta['t1']-base; c30,cut=T0+.3*(T1-T0),meta['cut']-base; HF=int(np.ceil(c30/3600))
L=pd.read_parquet(P+'losses.parquet'); L['inc']=jc.incidents(L.S.values,30); L=L.assign(S=L.S0,a=L.a0); L=L[(L.S>=c30)&(L.S<T1)].copy(); L['late']=L.S>=cut; L=L.reset_index(drop=True); lost=set(zip(np.round(L.a.values),L.nodes.values))
ok=np.flatnonzero((ja>=c30)&(je-ja>=7200)&(je<T1)&((ja>=cut)|(je<cut))); ok=ok[[(round(ja[i]),jn[i]) not in lost for i in ok]]; ok=rng.permutation(ok)[:60000]; hh=np.minimum(np.ceil(ja[ok]/3600).astype(int)+1,len(jat)-1); U=np.full(len(ok),-1)
for q in range(len(ok)): c=np.flatnonzero(jat[hh[q]]==ok[q]); U[q]=-1 if not len(c) else rng.choice(np.flatnonzero(holder==rng.choice(c)))
g=U>=0; C=pd.DataFrame(dict(unit=U[g],job=ok[g],a=ja[ok[g]],age=(je-ja)[ok[g]],nodes=jn[ok[g]],late=ja[ok[g]]>=cut)).sort_values('nodes').reset_index(drop=True); n=C.nodes.values; out=[]
for r in L.itertuples():
    lo,hi=np.searchsorted(n,r.nodes/2,'left'),np.searchsorted(n,r.nodes*2,'right')
    if hi<=lo: continue
    i=np.unique(rng.integers(lo,hi,4000)); i=i[(C.age.values[i]>=r.S-r.a)&(C.late.values[i]==r.late)]; i=rng.permutation(i)[:20]; out.append(pd.DataFrame(dict(id=r.Index,inc=r.inc,late=r.late,unit=C.unit.values[i],job=C.job.values[i],a=C.a.values[i],S=C.a.values[i]+r.S-r.a)))
Q=pd.concat(out,ignore_index=True); L['id']=L.index; A=pd.concat([L[['id','inc','late','unit','a','S']].assign(ctl=False),Q[['id','inc','late','unit','a','S']].assign(ctl=True)],ignore_index=True); A['pid']=A.index
R=[]
for r in A.itertuples(): k=np.arange(max(int(np.ceil(r.a/3600)),HF,int(np.floor(r.S/3600))-32),int(np.floor(r.S/3600))+1); R.append(np.c_[np.full(len(k),r.pid),k])
o=np.concatenate(R); X=A.loc[o[:,0]].reset_index(drop=True); X['h']=o[:,1]; X['lead']=(X.S-X.h*3600.)/60; print(SYS,'cases',int((~A.ctl).sum()),'controls',int(A.ctl.sum()),'rows',len(X))
def when(s,shift):
    x=X[['pid','lead']].assign(s=s); x['lead']-=60*shift; x=x[np.isfinite(x.s)]; a,b=x[(x.lead>=H0)&(x.lead<=H1)],x[(x.lead>=B0)&(x.lead<=B1)]; c=b.groupby('pid').size(); b=b[b.pid.isin(c[c>=2].index)]; m=a[['pid','s']].merge(b[['pid','s']],on='pid',suffixes=('','_b')); return ((m.s_b<m.s)+.5*(m.s_b==m.s)).groupby(m.pid).mean()
def ci(v): b=[rng.choice(v,len(v)).mean() for _ in range(2000)]; return round(v.mean(),3),*np.quantile(b,[.025,.975]).round(3),len(v)
T=[]
for nm in ('job','hw','both'):
    W=[]
    for s in (0,1,2):
        v=np.load(P+f'full_{nm}_{s}.npy',mmap_mode='r'); sc=np.asarray(v[X.h.values-HF,X.unit.values],float)
        for h in SH: w=when(sc,h); q=A.loc[w.index]; c=q.ctl.values; age=w[c].groupby(q.id[c].values).mean(); y=pd.DataFrame(dict(id=q.id[~c].values,inc=q.inc[~c].values,late=q.late[~c].values,d=w[~c].values)); y['d']-=age.reindex(y.id).values; W.append(y.dropna().assign(seed=s,shift=h))
    W=pd.concat(W).groupby(['late','inc','id','shift']).d.mean().unstack('shift')
    for late in (False,True):
        a=W.loc[late]; T.append(dict(model=nm,period='later' if late else 'selection',all_cases=ci(a[0].dropna().groupby('inc').mean().values)))
        for h in SH[1:]: b=a[[0,h]].dropna().groupby('inc').mean(); T[-1][f'real_{h}h'],T[-1][f'pretended_{h}h'],T[-1][f'real-pretended_{h}h']=round(b[0].mean(),3),round(b[h].mean(),3),ci((b[0]-b[h]).values)
T=pd.DataFrame(T); T.to_csv(f'/tmp/work/when/z10_{SYS}.csv',index=False); pd.set_option('display.width',250); print(T.to_string())
