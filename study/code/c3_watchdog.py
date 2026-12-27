"""A watchdog that only notices a dead node, D minutes after the loss, scored as if it were a predictor: share of incidents in which its alert precedes the clock by at least X minutes (incident means)."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'/tmp/work/toolkit'); import jobclock as jc
b=pd.read_parquet('/tmp/work/s3_base.parquet'); u=b[b.S.notna()&(b.cause=='silent node')]; w=u[u.labl.notna()]; m=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); t=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); t=t[t.j>=0].sort_values('S').drop_duplicates('j')
C={'Marconi100, job end':((u.e-u.S)/60,u.inc),'Marconi100, label':((w.e-w.S)/60+w.labl,w.inc),'Mira, job end':((m.END_TIMESTAMP-m.t).dt.total_seconds()/60,jc.incidents((m.t-pd.Timestamp('2010-01-01')).dt.total_seconds())),'Theta, job end':((t.e-t.S)/60,t.inc)}
o=[]
for k,(e,i) in C.items():
    for D in (0,1,2,5):
        r=dict(clock=k,delay=D); r.update({f'lead {x}':round(100*pd.Series(np.asarray(e)>=x+D).groupby(np.asarray(i)).mean().mean(),1) for x in (1,5,10,15,30,60)}); o.append(r)
O=pd.DataFrame(o); print(O.to_string(index=False)); O.to_csv('/tmp/work/c3_watchdog.csv',index=False)
