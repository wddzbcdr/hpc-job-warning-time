"""Did the 15-minute averaging hide a late sign? Node power every 20 s, the last minutes before the loss against 60 to 90 min before it, same node, one value per incident.
Jobs: those with power readings (p1_power.py), with the corrected loss times. "main" keeps the jobs of the main list (ended as NODE_FAIL), matched by start, end and number of nodes.
Output: results/power/p4_summary.csv. The largest value of a window is not compared, because the windows differ in length."""
import glob, sys, numpy as np, pandas as pd
OUT=sys.argv[1] if len(sys.argv)>1 else '/tmp/work'
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); l=pd.read_parquet('/mnt/project-files/paper2/data/tables/marconi100_losses.parquet').drop_duplicates(['job','a'])
m=b.reset_index()[['i','a','e','n']].merge(l[['a','E','nodes']],on='a'); main=set(m[((m.e-m.E).abs()<120)&(m.n==m.nodes)].i); R=[]
for f in sorted(glob.glob('/tmp/work/p1_*.parquet')):
    d=pd.read_parquet(f); d=d[d.kind=='job']
    for u,x in d.groupby('uid'):
        S,a=b.S[u],b.a[u]
        if not np.isfinite(S): continue          # the node completed other jobs after its last heartbeat (addendum AB)
        q=(x.t-S)/60; o=dict(m=f[-13:-8],inc=b.inc[u],uid=u,main=u in main)
        for nm,lo,hi in (('last 5 min',-5,0),('last 15 min',-15,0),('base',-90,-60)):
            w=x.p[(q>=lo)&(q<hi)].astype(float); ok=len(w)>=.8*(hi-lo)*3 and S+lo*60>a; o[nm+' level']=w.mean() if ok else np.nan; o[nm+' step']=w.diff().abs().mean() if ok else np.nan
        R.append(o)
R=pd.DataFrame(R); out=[]
for name,X in (('all',R),('main',R[R.main])):
    for w in ('last 5 min','last 15 min'):
        for s in ('level','step'):
            rng=np.random.default_rng(0); g=(X[f'{w} {s}']-X[f'base {s}']).groupby([X.m,X.inc]).mean().dropna().values; bt=[g[rng.integers(0,len(g),len(g))].mean() for _ in range(5000)]
            out.append(dict(jobs=name,window=w,what=s,incidents=len(g),difference_watt=g.mean(),low=np.quantile(bt,.025),high=np.quantile(bt,.975),share_higher=(g>0).mean()))
out=pd.DataFrame(out); out.to_csv(f'{OUT}/p4_summary.csv',index=False); print('nodes',len(R),'of them main',int(R.main.sum())); print(out.round(2).to_string(index=False))
