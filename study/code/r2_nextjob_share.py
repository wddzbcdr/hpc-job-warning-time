"""For a warning l minutes before the loss: which interrupted jobs were already running (a checkpoint could help) and which started later (only another placement could help)? Mean over the jobs of an incident."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'/tmp/tk'); import jobclock as jc
T='/tmp/work/tables/'; out=[]
for s,f in (('Marconi100','marconi100_job_losses'),('Stampede','stampede_losses'),('Mira','mira_losses'),('Theta','theta_losses')):
    L=pd.read_parquet(T+f+'.parquet').sort_values('S').drop_duplicates('job'); L=L[L.S>=L.a]; L['inc']=jc.incidents(L.S.values); r=(L.S-L.a)/3600; row=dict(system=s,incidents=L.inc.nunique(),median_run_h=r.groupby(L.inc).median().median())
    for h in (.25,1,6,24): row[f'started within {h} h']=(r<h).groupby(L.inc).mean().mean()
    out.append(row)
O=pd.DataFrame(out); O.to_csv('/tmp/work/anyunit/r2_nextjob_share.csv',index=False); print(O.round(3).to_string(index=False))
