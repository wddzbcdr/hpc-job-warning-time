"""Check of jobclock.who_when against n1_who_when.py: the Stampede model with both groups of inputs, last 40% of the period (paper: 0.735, 0.354, 0.338, difference 0.016)."""
import sys, glob, json, time, numpy as np, pandas as pd; sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
T0=time.time(); P='/tmp/work/fresco/'; meta=json.load(open('/mnt/project-files/paper2/data/tables/stampede_meta.json')); cut=meta['cut']; d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','last','nh','st']); hosts=np.sort(d.host.unique()); L=pd.read_parquet(P+'k_losses.parquet'); L=L[L.S>=cut].copy(); L['nodes']=L.nodes.fillna(1).clip(lower=1)
H=d[(d.st.astype(str)!='NODE_FAIL')&(d.a>=cut)&(d['last']-d.a>=7200)]; H=pd.DataFrame(dict(unit=np.searchsorted(hosts,H.host.values),a=H.a.values.astype(float),e=H['last'].values.astype(float),nodes=H.nh.fillna(1).clip(lower=1).values)); del d
Z=[z for z in (np.load(f) for f in sorted(glob.glob(P+'m/score_*.npz'))) if z['t'].max()>=cut]; t=np.concatenate([z['t'] for z in Z]).astype('f8'); k=t>=cut; u=np.searchsorted(hosts,np.concatenate([z['host'] for z in Z])[k]).astype('i4'); t=np.floor(t[k]/1800)*1800; R=[]
for s in (0,1,2):
    x=np.concatenate([z[f'both|{s}'] for z in Z])[k]; each,q=jc.who_when(pd.DataFrame(dict(t=t,unit=u,score=x)),L,H,seed=s); R.append(q); print(s,q.round(3).to_dict('index'),round(time.time()-T0),flush=True)
print(pd.concat(R).groupby(level=0,sort=False)['mean'].mean().round(3).to_dict())
