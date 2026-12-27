"""Who, when and the excess of when over jobs that did not fail: means over seeds with 95% intervals from resampled incidents. usage: n4_excess.py OUT.csv FILE..."""
import sys, numpy as np, pandas as pd
rng=np.random.default_rng(0); out=[]
for f in sys.argv[2:]:
    V=pd.read_parquet(f); V=V[V.inc.notna()]; name=f.split('/')[-1].replace('n1_','').replace('_loss.parquet','')
    for (nm,late),g in V.groupby(['model','late']):
        m=g.groupby(['inc','pid'])[['who','when','age']].mean(); m['excess']=m.when-m.age; m['age_same']=m.age.where(m.when.notna()); m['when_same']=m.when.where(m.age.notna()); r=dict(run=name,model=nm,period='later' if late else 'selection')
        for c in ('who','when','age','excess'):
            x=m[c].dropna().groupby('inc').mean().values; b=np.array([rng.choice(x,len(x)).mean() for _ in range(4000)]); r.update({c:x.mean(),c+'_lo':np.quantile(b,.025),c+'_hi':np.quantile(b,.975),'n_'+c:len(x)})
        for c in ('when_same','age_same'): r[c]=m[c].dropna().groupby('inc').mean().mean()   # only jobs with both values, so that the two differ by the excess
        out.append(r)
O=pd.DataFrame(out); O.to_csv(sys.argv[1],index=False); print(O.round(3)[['run','model','period','who','who_lo','who_hi','n_who','when','age','excess','excess_lo','excess_hi','n_excess']].to_string(index=False))
