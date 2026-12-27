"""Addendum A, tests A1 to A3 on Seren. S = start of a silence longer than 5 min that begins within 60 min before the recorded end E of a NODE_FAIL job and covers E (or ends at most 2 min before E). Placebo: E shifted by +-1..7 days."""
import numpy as np, pandas as pd, json
z=np.load('/tmp/acme/seren/cpu.npz'); t=z['t']; v=z['v']; N=v.shape[1]; ok=np.isfinite(v)
gaps=[]   # (server, last sample before the gap, first sample after it)
for j in range(N):
    p=t[ok[:,j]]; k=np.where(np.diff(p)>300)[0]; gaps+= [(j,int(p[i]),int(p[i+1])) for i in k]
    if p[-1]<t[-1]-300: gaps.append((j,int(p[-1]),int(4e9)))
    if p[0]>t[0]+300: gaps.append((j,0,int(p[0])))
G=np.array(gaps); print('gaps longer than 5 min:',len(G),'servers with one',len(np.unique(G[:,0])))
d=pd.read_csv('/tmp/acme/seren/trace_seren.csv',low_memory=False); f=d[d.state=='NODE_FAIL'].copy()
S=lambda c: pd.to_datetime(f[c],utc=True).astype('datetime64[s, UTC]').astype('int64').values
f['a'],f['e']=S('start_time'),S('end_time'); f=f.sort_values('e'); f=f[(f.e>t[0]+3600)&(f.e<t[-1]-300)].reset_index(drop=True); f['inc']=(f.e.diff()>1800).cumsum()
print('NODE_FAIL jobs in the telemetry period',len(f),'incidents',f.inc.nunique(),'nodes per job',f.node_num.value_counts().to_dict())
def match(e): m=(G[:,1]<=e)&(G[:,1]>e-3600)&(G[:,2]>=e-120); return G[m]
def run(shift=0):
    r=[]
    for q in f.itertuples():
        e=q.e+shift
        if e<t[0]+3600 or e>t[-1]-300: continue
        m=match(e); r.append((q.Index,q.inc,len(m),e-m[:,1].max() if len(m) else np.nan,e-m[:,1].min() if len(m) else np.nan,(m[:,2].min()-e) if len(m) else np.nan,q.node_num,len(m)>q.node_num+2))
    return pd.DataFrame(r,columns='i inc silent lag lagmax back nodes glob'.split())
R=run(); print(R.assign(e=pd.to_datetime(f.loc[R.i,'e'].values,unit='s'),lag=(R.lag/60).round(1),lagmax=(R.lagmax/60).round(1),back=(R.back/60).round(1),dur=(f.loc[R.i,'duration']/60).round(1).values,typ=f.loc[R.i,'type'].values).to_string())
R.to_parquet('/tmp/acme/seren/a3_real.parquet'); f.to_parquet('/tmp/acme/seren/a3_jobs.parquet')
u=R[~R.glob]; I=u.groupby('inc').agg(sil=('silent','max'),lag=('lag','median'))
print('incidents used',len(I),'dropped as global',R.inc.nunique()-len(I),'| with a silent server',(I.sil>0).mean().round(3),(I.sil>0).sum())
L=I.lag.dropna()/60; print('S->E minutes per incident, quantiles 10/25/50/75/90',np.quantile(L,[.1,.25,.5,.75,.9]).round(2).tolist() if len(L) else None,'per job',np.quantile(u.lag.dropna()/60,[.1,.25,.5,.75,.9]).round(2).tolist())
P=[]
for k in [x for x in range(-7,8) if x]:
    q=run(k*86400); q=q[~q.glob]; P.append((q.groupby('inc').silent.max()>0).agg(['sum','size']).tolist())
P=np.array(P); print('placebo, incidents with a silent server',P.sum(0),(P[:,0].sum()/P[:,1].sum()).round(3))
