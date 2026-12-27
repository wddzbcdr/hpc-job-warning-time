"""Addendum V, step 2 (Stampede, boosted trees): V1, V2 (train on the first 60 %, test on the later 40 %) and V3 (ten blocks in turn). usage: z2_when_trees.py"""
import sys, json, time, pickle, numpy as np, pandas as pd; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *
O='/tmp/work/when/'; T0=time.time(); say=lambda *x: print(*x,round(time.time()-T0),flush=True); rng=np.random.default_rng(0)
A=pd.read_parquet(O+'pairs.parquet'); z=np.load(O+'series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]
FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.])
F=changes(X,t,st,en,FLOOR,LAG,FAR); say('features',F.shape)
W=table(A,key,st,en,t); W.to_parquet(O+'rows.parquet'); say('rows in the windows',len(W))
m=A.set_index('pid'); W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); U=W[W.kind.str.startswith('loss')].reset_index(drop=True); R={}; M={}; res=[]
for s in (0,1,2):
    V=weights(U[U.part<12],A,s); M[s]=tree(F,V,s); E=U[U.part>=12]; q=M[s].predict_proba(F[E.row.values])[:,1]; R[s]=compare(when(E,q),A); V2=V; say('seed',s,'training rows',len(V),'positive',int(V.y.sum()),'incidents',V.inc.nunique())
o,g=summary([R[s] for s in (0,1,2)],rng); o.update(system='Stampede',design='first 60% -> later 40%',model='trees'); res.append(o); g.to_csv(O+'v1_incidents.csv'); say(o); pickle.dump(M,open(O+'trees.pkl','wb'))
S=[]
for s in (0,1,2):
    q=np.full(len(U),np.nan)
    for b in range(10): k=(U.part//2==b).values; V=weights(U[~k],A,s); q[k]=tree(F,V,s).predict_proba(F[U.row.values[k]])[:,1]
    S.append(compare(when(U,q),A)); say('ten blocks, seed',s)
o,g=summary(S,rng); o.update(system='Stampede',design='ten blocks in turn',model='trees'); res.append(o); g.to_csv(O+'v3_incidents.csv'); say(o); R=pd.DataFrame(res); R.to_csv(O+'v_trees.csv',index=False); print(R.round(3).to_string())
