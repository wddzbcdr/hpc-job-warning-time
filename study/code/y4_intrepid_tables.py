"""Addendum U: one row of Intrepid for the clock table and one for the opportunity figure (same formulas as r3_clock_table.py and e6_more_systems.py)."""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'/tmp/tk2'); import jobclock as jc
R='/mnt/project-files/paper2/results/'; L=pd.read_parquet('/tmp/work/intrepid/intrepid_losses.parquet'); rng=np.random.default_rng(0)
v=((L.E-L.S)/60).groupby(L.inc).median().values
q=np.array([(np.median(x),(x>=5).mean(),(x>=15).mean(),(x>=60).mean()) for x in (rng.choice(v,len(v)) for _ in range(4000))]); lo,hi=np.quantile(q,[.025,.975],axis=0); s=(np.median(v),(v>=5).mean(),(v>=15).mean(),(v>=60).mean())
row=dict(record='Intrepid, end of job',incidents=len(v),**{n+x:y for n,z in (('',s),('_lo',lo),('_hi',hi)) for x,y in zip(('median','ge5','ge15','ge60'),z)}); print({k:(round(x,3) if not isinstance(x,str) else x) for k,x in row.items()})
T=pd.read_csv(R+'clock/r3_all_systems.csv'); T=pd.concat([T[T.record!=row['record']],pd.DataFrame([row])],ignore_index=True); T.to_csv(R+'clock/r3_all_systems.csv',index=False)
c=jc.ceiling(L,leads=(15,)).iloc[0]; M=pd.read_csv(R+'ceiling/more_systems.csv'); M=pd.concat([M[M.name!='Intrepid'],pd.DataFrame([dict(name='Intrepid',v=round(c.incidents,3),incidents=L.inc.nunique(),**{'inc>=15_ci':f'{c.lo:.3f} {c.hi:.3f}'})])],ignore_index=True); M.to_csv(R+'ceiling/more_systems.csv',index=False); print(M.to_string())
te=((L.te-L.S)/60); print('task ends, median s',round(float(np.median(te))*60,2),'share within 1 min',round((te<=1).mean(),3),'10 min',round((te<=10).mean(),3))
