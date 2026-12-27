"""Mira task and job tables: one compact table each (no exit code is used to define an interruption; codes are kept only for a later description)."""
import pandas as pd, glob
R=[]
for f in sorted(glob.glob('/tmp/alcf/mira/ANL-ALCF-TH-MIRA_*.csv.gz')):
    d=pd.read_csv(f,low_memory=False); d.columns=[c.strip().upper() for c in d.columns]
    if not R: print(list(d.columns)); print(d.head(3).to_dict('records'))
    k=[c for c in ('ID','CONTROLSYSTEM_TASKID','LOCATION','TIME_START','TIME_END','COBALT_JOBID','EXITSTATUS','ERRTEXT','CORNER','IS_SUBBLOCK') if c in d.columns]; R.append(d[k])
t=pd.concat(R); 
for c in ('TIME_START','TIME_END'): t[c]=pd.to_datetime(t[c],format='ISO8601')
t=t.drop_duplicates(['CONTROLSYSTEM_TASKID','TIME_START','TIME_END']); t['LOCATION']=t.LOCATION.astype('category'); t['ERRTEXT']=t.ERRTEXT.astype(str).astype('category'); t.to_parquet('/tmp/alcf/red/tasks.parquet'); print('tasks',len(t),t.TIME_START.min(),t.TIME_END.max(),'task ids unique',t.CONTROLSYSTEM_TASKID.nunique(),'jobs',t.COBALT_JOBID.nunique())
J=pd.concat([pd.read_csv(f,low_memory=False,usecols=['COBALT_JOBID','START_TIMESTAMP','END_TIMESTAMP','QUEUED_TIMESTAMP','LOCATION','NODES_USED','WALLTIME_SECONDS','RUNTIME_SECONDS','USERNAME_GENID','QUEUE_NAME','MODE','EXIT_STATUS','RESID','COBALT_NUM_TASKS']) for f in sorted(glob.glob('/tmp/alcf/mira/ANL-ALCF-DJC-MIRA_*.csv.gz'))])
for c in ('START_TIMESTAMP','END_TIMESTAMP','QUEUED_TIMESTAMP'): J[c]=pd.to_datetime(J[c],format='ISO8601')
J=J.drop_duplicates(['COBALT_JOBID','START_TIMESTAMP']); J.to_parquet('/tmp/alcf/red/jobs.parquet'); print('jobs',len(J),J.START_TIMESTAMP.min(),J.END_TIMESTAMP.max(),'nodes',J.NODES_USED.describe().round(0).to_dict())
