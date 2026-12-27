"""Mira, addendum C steps 2 and 3. Tasks and jobs ended by a hardware event; how late does the job record end? No exit code is used."""
import pandas as pd, numpy as np, glob
T=pd.read_parquet('/tmp/alcf/red/tasks.parquet').set_index('CONTROLSYSTEM_TASKID').sort_index(); J=pd.read_parquet('/tmp/alcf/red/jobs.parquet')
F=[]
for f in sorted(glob.glob('/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet')):
    if f.endswith('_msg.parquet'): continue
    d=pd.read_parquet(f,filters=[('SEVERITY','==','FATAL')]); F.append(d)
F=pd.concat(F).sort_values('t'); F.to_parquet('/tmp/alcf/red/fatal.parquet'); print('FATAL events',len(F),F.t.min(),F.t.max())
SOFT={'Software_Error','Process','ELF_Image','Job','Block'}; f=F[F.CTLACTION.fillna('').str.contains('END_JOB')&F.JOBID.notna()].astype({'JOBID':'i8'}); n0=f.JOBID.nunique()
f=f.join(T[['TIME_START','TIME_END','COBALT_JOBID','LOCATION','ERRTEXT']].rename(columns={'LOCATION':'TASK_LOC'}),on='JOBID',how='inner'); n1=f.JOBID.nunique(); f=f[(f.t>=f.TIME_START)&(f.t<=f.TIME_END)]; n2=f.JOBID.nunique(); print('tasks named by a FATAL END_JOB event',n0,'known',n1,'event inside the run',n2)
f['hard']=~f.CATEGORY.isin(SOFT); print('tasks by category of the first event',f.groupby('JOBID').first().CATEGORY.value_counts().to_dict())
h=f[f.hard].groupby('JOBID').first().reset_index(); print('hardware-ended tasks',len(h)); print(h.MSG_ID.value_counts().head(15).to_dict()); print('task end texts',h.ERRTEXT.astype(str).str.strip().str.replace(r'\d+','#',regex=True).value_counts().head(8).to_dict())
h['task_lag']=(h.TIME_END-h.t).dt.total_seconds(); h=h[h.COBALT_JOBID.notna()].astype({'COBALT_JOBID':'i8'}); j=h.sort_values('t').groupby('COBALT_JOBID').first().reset_index().merge(J,on='COBALT_JOBID',how='left'); j=j[(j.START_TIMESTAMP<=j.t)&(j.t<=j.END_TIMESTAMP+pd.Timedelta('10min'))].sort_values('t')
j['job_lag']=(j.END_TIMESTAMP-j.t).dt.total_seconds(); j['ran_min']=(j.t-j.START_TIMESTAMP).dt.total_seconds()/60; j['task_ran_min']=(j.t-j.TIME_START).dt.total_seconds()/60; j['inc']=(j.t.diff()>pd.Timedelta('30min')).cumsum(); j.to_parquet('/tmp/alcf/red/interrupted.parquet')
print('jobs with a hardware-ended task',len(j),'incidents',j.inc.nunique(),'first',j.t.min(),'last',j.t.max(),'by year',j.t.dt.year.value_counts().sort_index().to_dict())
q=lambda x: x.quantile([.05,.1,.25,.5,.75,.9,.95]).round(1).tolist()
print('TASK end minus S, s: per task',q(j.task_lag),'per incident',q(j.groupby('inc').task_lag.median())); print('JOB end minus S, s: per job',q(j.job_lag),'per incident',q(j.groupby('inc').job_lag.median())); print('job end within 2 min of S',(j.job_lag<=120).mean().round(3),'5 min',(j.job_lag<=300).mean().round(3),'later than 30 min',(j.job_lag>1800).mean().round(3)); print('by mode',j.groupby('MODE').job_lag.agg(['size','median']).sort_values('size').tail(6).round(0).to_dict('index'))
rng=np.random.default_rng(0); m=j.groupby('inc').job_lag.median().values/60; b=[np.median(rng.choice(m,len(m))) for _ in range(2000)]; print('median job lag per incident, min',np.median(m).round(2),'95% CI',np.quantile(b,[.025,.975]).round(2)); m=j.groupby('inc').task_lag.median().values/60; b=[np.median(rng.choice(m,len(m))) for _ in range(2000)]; print('median task lag per incident, min',np.median(m).round(2),'95% CI',np.quantile(b,[.025,.975]).round(2))
