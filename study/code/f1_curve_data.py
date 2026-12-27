"""Figure data: percentile score of the failing node by time to the last sign of life, mean over the three seeds first, then over incidents; interval by incident bootstrap."""
import pandas as pd, numpy as np, json
B=[-1440,-720,-360,-180,-90,-60,-45,-30,-15,0,10,20,30]; rng=np.random.default_rng(0); D=pd.concat([pd.read_parquet(f'/tmp/work/b13_seed{s}.parquet').assign(seed=s) for s in (0,1,2)]); D['bin']=pd.cut(D.d,B); O=[]
for bn,g in D.groupby('bin',observed=True):
    r=dict(lo=bn.left,hi=bn.right,mid=(bn.left+bn.right)/2,incidents=int(g.inc.nunique()),nodes=int(g.n.nunique()))
    for s in 'ABC':
        v=g.groupby(['inc','seed'])[s].mean().groupby('inc').mean().values; bt=np.array([v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]); r[s]=round(v.mean(),3); r[s+'lo'],r[s+'hi']=np.quantile(bt,[.025,.975]).round(3)
    O.append(r)
O=pd.DataFrame(O); print(O.to_string()); O.to_csv('/tmp/work/f1_curve.csv',index=False)
b=pd.read_parquet('/tmp/work/s1_inc_clocks.parquet'); print(b.columns.tolist(), len(b)); print(b.describe().round(1).to_string())
