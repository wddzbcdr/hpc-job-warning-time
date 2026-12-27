"""Exploratory, after the frozen test: what do nodes of NODE_FAIL jobs without a visible loss do around the end of the job?"""
import glob, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
d=pd.read_parquet('/tmp/lisa/h_lisa.parquet'); sys.argv=['x']; 
import re
src=open('/tmp/lisa/s2_lisa.py').read(); exec(src[src.index('def expand'):src.index("assert expand")])
want=[]
for i,r in enumerate(d.itertuples()):
    for x in expand(r.node): want.append((x,i,r.a,r.e))
W=pd.DataFrame(want,columns=['node','job','a','e'])
def one(f):
    t=pq.read_table(f,columns=['node','ts','up','node_time_seconds','node_boot_time_seconds','node_load1','node_power_usage','node_procs_running']).to_pandas(); t['node']=t.node.astype(str); t['s']=t.ts/1000.; out=[]
    for n,g in t.groupby('node'):
        w=W[W.node==n]
        if not len(w): continue
        g=g.sort_values('s'); s=g.s.values
        for r in w.itertuples():
            i,k=np.searchsorted(s,[r.e-7200,r.e+7200])
            if k-i<2: out.append((r.job,n,k-i)+(np.nan,)*12); continue
            h=g.iloc[i:k]; q=h[h.node_time_seconds.notna()&(h.up!=0)]
            if len(q)<2: out.append((r.job,n,k-i)+(np.nan,)*12); continue
            v=q.s.values; gp=np.diff(v); m=int(gp.argmax()); bt=q.node_boot_time_seconds.values; ch=np.flatnonzero(np.diff(bt)>60); pre=q[(q.s<r.e-600)&(q.s>max(r.a,r.e-3600))]; post=q[(q.s>r.e+300)&(q.s<r.e+3600)]
            out.append((r.job,n,len(q),gp.max(),(v[m]-r.e)/60,len(ch),(v[ch[0]]-r.e)/60 if len(ch) else np.nan,(bt[ch[0]+1]-r.e)/60 if len(ch) else np.nan,gp[ch[0]] if len(ch) else np.nan,pre.node_load1.median(),post.node_load1.median(),pre.node_power_usage.median(),post.node_power_usage.median(),pre.node_procs_running.median(),post.node_procs_running.median()))
    return out
if __name__=='__main__':
    with Pool(4) as p: r=sum(p.map(one,sorted(glob.glob('/tmp/lisa/red/*.parquet')),chunksize=5),[])
    o=pd.DataFrame(r,columns='job node n maxgap gap_at nboot last_before boot_at gap_boot load0 load1 pw0 pw1 run0 run1'.split()); o.to_parquet('/tmp/lisa/x1_look.parquet'); print(len(o)); print(o.describe().round(1).to_string())
