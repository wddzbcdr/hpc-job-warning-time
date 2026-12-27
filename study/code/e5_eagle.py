"""Eagle (NLR, Slurm): how long had jobs run when a node failure ended them? Job tables only, so the recorded end stands for the loss."""
import bz2, json, glob, sys, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
R=[]
for f in sorted(glob.glob('/tmp/ext/eagle/*.bz2')):
    n=0
    for l in bz2.open(f,'rt'):
        r=json.loads(l); n+=1
        if r['state']=='NODE_FAIL': R.append((f[-16:-9],r['job_id'],r['start_time'],r['end_time'],r['nodes_used'],len(r['nodelist'] or []),r['partition'],r['user'],r['wallclock_used']))
    print(f[-16:-9],'jobs',n)
d=pd.DataFrame(R,columns='month id a S nodes listed part user used'.split()); d['a0'],d['S0']=d.a,d.S
for c in ('a','S'): d[c]=pd.to_datetime(d[c],utc=True).astype('datetime64[ns, UTC]').astype('int64')/1e9
print(len(d),d.month.value_counts().to_dict(),'without a start',d.a.isna().sum()); d=d[d.a>0].sort_values('S'); d['nodes']=d.nodes.fillna(1).clip(lower=1); d['unit']=0; d['inc']=jc.incidents(d.S.values,30); print('incidents',d.inc.nunique(),'by month',d.groupby('month').inc.nunique().to_dict()); print(((d.S-d.a)/60).describe(percentiles=[.1,.25,.5,.75,.9]).round(1).to_dict()); print(jc.ceiling(d).round(3).to_string(index=False)); print('largest incident',d.inc.value_counts().iloc[0]); d.to_parquet('/tmp/work/e5_eagle.parquet')
