"""Post-hoc second look at MIT Supercloud (addendum A named the jobs' own series; those turned out to belong to the rerun after a requeue).
Node-level records every 5 min: last record before the recorded end E and first record after it, for every node of a NODE_FAIL job. Placebo: same nodes, E shifted by +-1..7 days."""
import pandas as pd, numpy as np, ast
d=pd.read_csv('/tmp/dl/sc/slurm-log.csv',low_memory=False,usecols=['id_job','state','time_start','time_end','nodelist','kill_requid','flags']); f=d[d.state==7].copy(); f['nodelist']=f.nodelist.map(ast.literal_eval)
want=set(x for l in f.nodelist for x in l); T={}
for ch in pd.read_csv('/tmp/dl/sc/node-data.csv',usecols=['Node','Time'],chunksize=4_000_000):
    c=ch[ch.Node.isin(want)]
    for n,g in c.groupby('Node'): T.setdefault(n,[]).append(g.Time.values.astype('int64'))
T={n:np.unique(np.concatenate(v)) for n,v in T.items()}; t0=min(v[0] for v in T.values()); t1=max(v[-1] for v in T.values()); print('nodes wanted',len(want),'found',len(T),pd.to_datetime([t0,t1],unit='s'))
dd=np.concatenate([np.diff(v) for v in T.values()]); print('step quantiles s',np.quantile(dd,[.01,.5,.9,.99,.999]))
def look(n,e):
    v=T.get(n); 
    if v is None: return None
    i=np.searchsorted(v,e,'right'); return ((e-v[i-1])/60 if i else np.nan,(v[i]-e)/60 if i<len(v) else np.nan)
R=[]
for q in f.itertuples():
    for n in q.nodelist:
        if q.time_end<t0+3600: continue
        a=look(n,q.time_end); R.append((q.time_end,q.id_job,n,len(q.nodelist),*(a or (np.nan,np.nan))))
r=pd.DataFrame(R,columns='e job node nodes before after'.split()); r['gap']=r.before+r.after; r['silent']=(r.gap>11)&(r.before>5.5); r['t']=pd.to_datetime(r.e,unit='s')
print(r.drop_duplicates(['e','node']).sort_values(['e','before'],ascending=[True,False]).round(1)[['t','node','nodes','before','after','gap','silent']].to_string())
P=[]
for k in [x for x in range(-7,8) if x]:
    for e,n in r[['e','node']].drop_duplicates().itertuples(index=False):
        a=look(n,e+k*86400)
        if a and t0+3600<e+k*86400<t1-3600: P.append(a[0]+a[1]>11 and a[0]>5.5)
print('placebo silent share',np.mean(P).round(4),len(P))
