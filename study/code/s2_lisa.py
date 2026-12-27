"""SURF Lisa, step 2 (addendum H): match node-failure jobs with the last sign of life of their nodes."""
import re, numpy as np, pandas as pd, sys
def expand(s):
    out=[]
    for m in re.finditer(r'([a-z]+\d*[a-z]*)(\[[^\]]*\]|\d*)',str(s)):
        p,b=m.groups()
        if b.startswith('['):
            for q in b[1:-1].split(','):
                if '-' in q: a,c=q.split('-'); out+=[f'{p}{k}' for k in range(int(a),int(c)+1)]
                elif q: out.append(p+q)
        else: out.append(p+b)
    return out
assert expand('r10n[16,20,25],r11n28,r15n[18,27-28]')==['r10n16','r10n20','r10n25','r11n28','r15n18','r15n27','r15n28'], expand('r10n[16,20,25],r11n28,r15n[18,27-28]')
sec=lambda x: x.astype('datetime64[ns]').astype('int64')/1e9
j=pd.read_parquet('/tmp/lisa/jobs.parquet'); n=j[j.state=='NODE_FAIL'].copy(); n['a']=sec(n.start_date); n['e']=sec(n.end_date)
c=pd.read_parquet('/tmp/lisa/coverage.parquet').groupby('node').agg(first=('first','min'),last=('last','max')); T0,T1=c['first'].min(),c['last'].max()
G=pd.read_parquet('/tmp/lisa/silences.parquet'); b=pd.read_parquet('/tmp/lisa/nodes_per_slot.parquet').nodes; full=b.median(); print('NODE_FAIL jobs',len(n),'ending inside the telemetry',int(((n.e>=T0)&(n.e<=T1)).sum()),'median nodes per slot',full)
n=n[(n.e>=T0)&(n.e<=T1)]; n['nodes']=[ [x for x in expand(v) if x in c.index and c['first'][x]<=e<=c['last'][x]+86400] for v,e in zip(n.node,n.e)]; print('with a node in the telemetry',int((n.nodes.str.len()>0).sum())); n=n[n.nodes.str.len()>0].reset_index(drop=True)
g={k:v.sort_values('last') for k,v in G.groupby('node')}
rows=[]
for i,r in n.iterrows():
    best=None; fleet=False; never=None
    for x in r.nodes:
        v=g.get(x)
        if v is None: continue
        v=v[(v['last']>=r.a)&(v['last']<=r.e+300)]
        for q in v.itertuples():
            s=int(q.last//300)+1; miss=b.reindex(range(s,s+1)).fillna(0).min()<full/2
            ok=np.isfinite(q.back) and q.boot1>q.boot0+60
            if ok and miss: fleet=True; continue
            if ok and (best is None or abs(q.last-r.e)<abs(best[0]-r.e)): best=(q.last,x,q.back)
            if not np.isfinite(q.back) and not miss and (never is None or abs(q.last-r.e)<abs(never[0]-r.e)): never=(q.last,x)
    rows.append((best[0] if best else np.nan,best[1] if best else None,best[2] if best else np.nan,fleet and best is None,never[0] if never else np.nan))
n[['S','fail','back','fleet','S_never']]=pd.DataFrame(rows,index=n.index)
def report(d,tag):
    d=d.copy(); t=d.S.fillna(d.e).values; o=np.argsort(t,kind='stable'); k=np.empty(len(t),int); k[o]=np.r_[0,np.cumsum(np.diff(t[o])>1800)]; d['inc']=k; d['lag']=(d.e-d.S)/60
    vis=d.groupby('inc').S.apply(lambda x: x.notna().any()); m=d.dropna(subset=['S']).groupby('inc').lag.median(); rng=np.random.default_rng(0)
    bs=[np.median(rng.choice(m.values,len(m))) for _ in range(4000)]; vb=[rng.choice(vis.values,len(vis)).mean() for _ in range(4000)]
    print(f'== {tag}: jobs {len(d)}, incidents {len(vis)}, with a visible loss {vis.mean():.3f} ({np.quantile(vb,.025):.2f}-{np.quantile(vb,.975):.2f}), jobs with visible loss {d.S.notna().mean():.3f}')
    print('E-S by incident: n',len(m),'median %.2f (%.2f-%.2f)'%(m.median(),*np.quantile(bs,[.025,.975])),'10-90%% %.2f-%.2f'%tuple(m.quantile([.1,.9])),{x:round(float((m>=x).mean()),3) for x in (5,10,15,30,60)}); return d
print('fleet-wide gaps, undetermined',int(n.fleet.sum())); d=report(n[~n.fleet],'addendum H'); d.drop(columns=['nodes','start_date','end_date','submit_date']).to_parquet('/tmp/lisa/h_lisa.parquet')
m=n[~n.fleet].copy(); m['S']=m.S.fillna(m.S_never); report(m,'sensitivity: nodes that never came back count as lost')
