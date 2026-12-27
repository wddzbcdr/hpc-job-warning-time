"""Mira: all WARN events that name a node board, and all FATAL events by node board, as compact arrays (seconds since 2013-01-01, board index, message index)."""
import pandas as pd, numpy as np, glob, json, re
T0=pd.Timestamp('2013-01-01'); B={}; M={}; O=[]; FO=[]
def code(D,s):
    u=pd.unique(s); 
    for x in u: D.setdefault(x,len(D))
    return s.map(D).values
for f in sorted(glob.glob('/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet')):
    if f.endswith('_msg.parquet'): continue
    d=pd.read_parquet(f,columns=['SEVERITY','t','LOCATION','MSG_ID'],filters=[('SEVERITY','in',['WARN','FATAL'])]); n=len(d); d['b']=d.LOCATION.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False); k=d.b.notna()&d.t.notna(); print(f.split('_')[1],'WARN and FATAL',n,'with a node board',int(k.sum()),flush=True); d=d[k]
    s=((d.t-T0).dt.total_seconds()).values; b=code(B,d.b); m=code(M,d.MSG_ID); w=(d.SEVERITY=='WARN').values
    O.append((s[w].astype('f8'),b[w].astype('i2'),m[w].astype('i2'))); FO.append((s[~w].astype('f8'),b[~w].astype('i2'),m[~w].astype('i2')))
c=lambda L,i: np.concatenate([x[i] for x in L]); o=np.argsort(c(O,0)); fo=np.argsort(c(FO,0))
np.savez('/tmp/alcf/red/warn.npz',t=c(O,0)[o],b=c(O,1)[o],m=c(O,2)[o],ft=c(FO,0)[fo],fb=c(FO,1)[fo],fm=c(FO,2)[fo],boards=np.array(list(B)),msgs=np.array(list(M))); print('WARN',len(o),'FATAL',len(fo),'boards',len(B),'messages',len(M))
