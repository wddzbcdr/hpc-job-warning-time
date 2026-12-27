# fine clock offset: how many servers jump in CPU load around the start and the end of large jobs (NODE_FAIL jobs not used)
import numpy as np, pandas as pd
z=np.load('/tmp/acme/seren/cpu.npz'); t=z['t']; v=z['v']
d=pd.read_csv('/tmp/acme/seren/trace_seren.csv',low_memory=False); d=d[(d.state!='NODE_FAIL')&(d.node_num>=16)&(d.duration>600)]
S=lambda c: pd.to_datetime(d[c],utc=True).astype('datetime64[s, UTC]').astype('int64').values
st,en=S('start_time'),S('end_time'); print('large jobs',len(d))
g=np.arange(t[0],t[-1],15); ix=np.searchsorted(t,g); V=v[np.minimum(ix,len(t)-1)]; J=np.abs(V[4:]-V[:-4])>10; n=J.sum(1).astype(float)   # servers whose load moved by more than 10 points within 1 min
for name,x in (('start',st),('end',en)):
    x=x[(x>g[0]+7200)&(x<g[-1]-7200)]; k=(x-g[0])//15; L=np.arange(-240,241); m=np.array([n[k+l].mean() for l in L]); base=np.median(m); o=np.argsort(-m)[:6]
    print(name,len(x),'base',round(base,2),'peaks (offset s, servers moving):',[(int(L[i]*15),round(m[i],1)) for i in o])
