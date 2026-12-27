import sys; sys.path.insert(0,'/mnt/project-files/paper2/code'); sys.argv=['x','stampede','/dev/shm/r4','/tmp/work/rep/dbg','2','free']
import os; os.makedirs('/tmp/work/rep/dbg',exist_ok=True)
s=open('/mnt/project-files/paper2/code/ab5_replay.py').read(); s=s[:s.index("say('candidate sets'")]
exec(s)
import numpy as np
size=np.diff(P0); print('N',N,'pool size per slot quantiles',np.quantile(size[size>0],[.1,.25,.5,.75,.9]))
c,l1,l2,iv,ev_,evw,tab=SETS['1|5']; x=c['both']; bc=code(x)
print('pool at the warnings', np.mean(size[bc]), 'mean of 1/pool', np.mean(1/size[bc]), '1/N', 1/N)
# at the losses: warnings in the window
t=np.sort(x.t.values); f=l1.sort_values('S').drop_duplicates('job').copy(); f['k']=np.searchsorted(t,f.S-15*60,'right')-np.searchsorted(t,np.maximum(f.S-90*60,f.a),'left'); f['pool']=size[((f.S-3600)//1800).astype(int)-s0]
g=f[f.k>0]; print(len(g),'losses with a warning in the window'); print(g[['S','nodes','units','k','pool']].describe().round(1).to_string())
g=g.assign(p1=1-(1-np.minimum(g.units/N,1))**g.k, p2=1-(1-np.minimum(g.units/g.pool,1))**g.k); print(g.groupby('inc')[['p1','p2']].apply(lambda q:1-(1-q).prod()).sum())
print(g.sort_values('p1').tail(8)[['nodes','units','k','pool','p1','p2']].round(3).to_string())
