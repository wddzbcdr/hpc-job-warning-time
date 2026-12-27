"""How late are the usual clocks, and how often would an alert raised only at the moment of death count as an X-minute warning? Share of incidents (mean over the jobs of an incident) with clock - S >= X.
Clocks: E = recorded job end (all systems), L = first bad snapshot of the failing node (Marconi100)."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'/tmp/work/toolkit'); import jobclock as jc
rng=np.random.default_rng(0); XS=(5,10,15,30,60); out=[]
def add(nm,err,inc):
    d=pd.DataFrame(dict(e=np.asarray(err,float),i=np.asarray(inc))).dropna(); g=d.groupby('i').e
    r=dict(clock=nm,incidents=d.i.nunique(),median=g.median().median())
    for x in XS:
        f=(d.e>=x).groupby(d.i).mean().values; b=[f[rng.integers(0,len(f),len(f))].mean() for _ in range(2000)]; r[f'>={x}']=f'{100*f.mean():.0f}% ({100*np.quantile(b,.025):.0f}-{100*np.quantile(b,.975):.0f})'
    out.append(r)
b=pd.read_parquet('/tmp/work/s3_base.parquet'); print(b[['S','e','labl','sil','hb','cause']].describe().round(2).to_string()); print(b.cause.value_counts().to_dict(), b.ref.head(3).tolist() if 'ref' in b else '')
u=b[b.S.notna()&(b.cause=='silent node')]; add('Marconi100 E',(u.e-u.S)/60,u.inc); w=u[u.labl.notna()]; add('Marconi100 L',(w.e-w.S)/60+w.labl,w.inc)
m=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); m['inc']=jc.incidents(m.t.astype('int64')/1e9 if m.t.dtype.kind=='M' and str(m.t.dtype).endswith('[ns]') else (m.t-pd.Timestamp('2010-01-01')).dt.total_seconds()); add('Mira E',(m.END_TIMESTAMP-m.t).dt.total_seconds()/60,m.inc)
t=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); t=t[t.j>=0].sort_values('S').drop_duplicates('j'); add('Theta E',(t.e-t.S)/60,t.inc)
O=pd.DataFrame(out); print(O.to_string(index=False)); O.to_csv('/tmp/work/c1_clock_error.csv',index=False)
