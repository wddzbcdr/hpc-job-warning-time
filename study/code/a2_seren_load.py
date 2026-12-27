# AcmeTrace Seren: per-server series to a compact presence matrix (15 s grid)
import sys, numpy as np, pandas as pd, time
src, out = sys.argv[1], sys.argv[2]
t0=time.time(); T=[]; V=[]
for ch in pd.read_csv(src, chunksize=20000, low_memory=False):
    T.append(ch.iloc[:,0].astype(str).values); V.append(ch.iloc[:,1:].apply(pd.to_numeric,errors='coerce').values.astype('float32')); cols=list(ch.columns[1:])
T=np.concatenate(T); V=np.concatenate(V); t=pd.to_datetime(pd.Series(T),errors='coerce')
print('rows',V.shape,'first',T[:3],'last',T[-2:], 'bad time',int(t.isna().sum()), round(time.time()-t0),'s')
np.savez(out, t=t.values.astype('datetime64[s]').astype('int64'), v=V, cols=np.array(cols))
dt=np.diff(t.values.astype('datetime64[s]').astype('int64')); u,c=np.unique(dt,return_counts=True); o=np.argsort(-c)[:12]; print('steps',[(int(u[i]),int(c[i])) for i in o])
ok=np.isfinite(V); print('servers',V.shape[1],'present share',ok.mean().round(3),'per-server quantiles',np.quantile(ok.mean(0),[0,.05,.25,.5,.75,1]).round(3)); z=(V==0)&ok; print('zero share',z.mean().round(4))
