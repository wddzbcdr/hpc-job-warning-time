# which clock does the Seren job table use? cross-correlate allocated work with measured load, NODE_FAIL jobs not used
import numpy as np, pandas as pd
z=np.load('/tmp/acme/seren/cpu.npz'); t=z['t']; v=z['v']
d=pd.read_csv('/tmp/acme/seren/trace_seren.csv',low_memory=False); d=d[d.state!='NODE_FAIL']
s=pd.to_datetime(d.start_time,errors='coerce',utc=True); e=pd.to_datetime(d.end_time,errors='coerce',utc=True); k=s.notna()&e.notna(); s=s[k].astype('int64').values//10**9 if str(s.dtype).endswith('ns, UTC]') else s[k].astype('datetime64[s, UTC]').astype('int64').values; e=e[k].astype('datetime64[s, UTC]').astype('int64').values; w=d[k].cpu_num.values.astype(float); wn=d[k].node_num.values.astype(float); g=d[k].gpu_num.values.astype(float)
print(pd.to_datetime(s.min(),unit='s'),pd.to_datetime(s.max(),unit='s'))
G=np.arange(t[0]-13*3600,t[-1]+13*3600,300)
def load(x):
    a=np.zeros(len(G)+1); i=np.searchsorted(G,s); j=np.searchsorted(G,e); np.add.at(a,i,x); np.add.at(a,j,-x); return np.cumsum(a)[:-1]
idx=np.searchsorted(t,G); m=np.nanmean(v,1); b=np.array([m[max(0,i-20):i].mean() if 20<i<len(m) else np.nan for i in idx])
for name,x in (('cpu',w),('gpu',g)):
    a=load(x); da=pd.Series(a).diff(6).values; r=[]
    for h in np.arange(-12,12.01,.5):
        q=int(h*12); bs=np.roll(b,-q); db=pd.Series(bs).diff(6).values; ok=np.isfinite(db)&np.isfinite(da); ok[:160]=False; ok[-160:]=False; r.append((round(float(np.corrcoef(da[ok],db[ok])[0,1]),3),float(h)))
    print(name,'best shifts of the telemetry clock (h):',sorted(r,reverse=True)[:5],'at 0:',[x for x in r if x[1]==0],'at 8:',[x for x in r if x[1]==8],'at -8:',[x for x in r if x[1]==-8])
