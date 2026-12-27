"""Mira: is the loss of a job the loss of one of its tasks? Compare the job (start, nodes, end) with the task that the fatal event names (start, nodes, end)."""
import numpy as np, pandas as pd
i=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); s=lambda x: pd.to_datetime(x).astype('int64')/(1e9 if str(pd.to_datetime(x).dtype).endswith('ns]') else 1e6)
t=pd.read_parquet('/tmp/alcf/red/tasks.parquet',columns=['ID','LOCATION','TIME_START','TIME_END','COBALT_JOBID']); 
i['S']=s(i.t); i['JA']=s(i.START_TIMESTAMP); i['JE']=s(i.END_TIMESTAMP); i['TA']=s(i.TIME_START); i['TE']=s(i.TIME_END); i['tn']=i.TASK_LOC.str.extract(r'-(\d+)$')[0].astype(float); i['jn']=i.NODES_USED.astype(float)
t=t[t.COBALT_JOBID.isin(i.COBALT_JOBID)].copy(); t['a']=s(t.TIME_START); t['b']=s(t.TIME_END); t['n']=t.LOCATION.str.extract(r'-(\d+)$')[0].astype(float)
m=t.merge(i[['COBALT_JOBID','S','TA']],on='COBALT_JOBID'); at=m[(m.a<=m.S)&(m.b>=m.S-30)]; run=at.groupby('COBALT_JOBID').size(); i['running_tasks']=i.COBALT_JOBID.map(run).fillna(0); i['tasks']=i.COBALT_JOBID.map(t.groupby('COBALT_JOBID').size()).fillna(0)
print('jobs',len(i),'with one task in total',(i.tasks<=1).mean().round(3),'with one task running at the loss',(i.running_tasks<=1).mean().round(3)); jl=(i.JE-i.S)/60; tl=(i.TE-i.S)/60
print('job end minus loss: median',jl.median().round(2),'>=15 min',(jl>=15).mean().round(3),'| task end minus loss: median',tl.median().round(2),'>=5',(tl>=5).mean().round(3),'>=15',(tl>=15).mean().round(3))
late=jl>=15; print('of the jobs that ended 15 min or more after the loss: several tasks',(i.tasks[late]>1).mean().round(3),'other tasks running at the loss',(i.running_tasks[late]>1).mean().round(3))
jb=np.maximum(i.S-i.JA,0)/3600*i.jn; tb=np.maximum(i.S-i.TA,0)/3600*i.tn; print(f'lost work: job view {jb.sum():,.0f}, task view {tb.sum():,.0f} node-hours, ratio {tb.sum()/jb.sum():.3f}; one-task jobs hold {jb[i.tasks<=1].sum()/jb.sum():.3f} of the job view')
for x in (5,15,30,60): print(f'ran {x} min before the loss: job {((i.S-i.JA)/60>=x).groupby(i.inc).mean().mean():.3f} task {((i.S-i.TA)/60>=x).groupby(i.inc).mean().mean():.3f}')
i[['COBALT_JOBID','S','JA','JE','TA','TE','tn','jn','running_tasks','tasks','inc']].to_parquet('/tmp/work/h3_mira_task.parquet')
