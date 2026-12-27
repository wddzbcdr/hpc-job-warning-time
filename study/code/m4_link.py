"""Mira, addendum C steps 1 and 2: check the clock of the events against the tasks, then find the tasks and jobs ended by a hardware event. Years given on the command line."""
import pandas as pd, numpy as np, glob, sys
Y=sys.argv[1:]; T=pd.read_parquet('/tmp/alcf/red/tasks.parquet'); T=T.set_index('CONTROLSYSTEM_TASKID').sort_index(); A=[]
for f in sorted(glob.glob('/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet')):
    if f.endswith('_msg.parquet') or (Y and not any(y in f.split('_')[1] for y in Y)): continue
    d=pd.read_parquet(f,filters=[('JOBID','>',0)]); A.append(d)
d=pd.concat(A); d=d[d.JOBID.notna()].astype({'JOBID':'i8'}); print('events with a task number',len(d),'known tasks',d.JOBID.isin(T.index).mean().round(4))
d=d.join(T[['TIME_START','TIME_END','COBALT_JOBID']],on='JOBID',how='inner'); r={}
for h in (-6,-5,-1,0,1,5,6): s=d.t+pd.Timedelta(hours=h); r[h]=round(float(((s>=d.TIME_START-pd.Timedelta('60s'))&(s<=d.TIME_END+pd.Timedelta('60s'))).mean()),4)
print('share of events inside their task after a shift of h hours',r)
f=d[(d.SEVERITY=='FATAL')&d.CTLACTION.fillna('').str.contains('END_JOB')]; print('FATAL with END_JOB and a task number',len(f),'tasks',f.JOBID.nunique()); print(f.CATEGORY.value_counts().to_dict())
