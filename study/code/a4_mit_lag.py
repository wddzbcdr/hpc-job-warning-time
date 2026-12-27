"""Addendum A on MIT Supercloud: recorded end minus last sample of the job's own CPU series (epoch) and GPU series (local time, US Eastern)."""
import pandas as pd, numpy as np, json, os
R=json.load(open('/tmp/dl/sc/nf_files.json')); d=pd.read_csv('/tmp/dl/sc/slurm-log.csv',low_memory=False,usecols=['id_job','state','time_start','time_end','nodelist']); f=d[d.state==7].set_index('id_job'); out=[]
for k,j,p,z in R:
    if p.endswith('-summary.csv'): continue
    o='/tmp/dl/sc/nf/'+p.split('/')[-3]+'_'+p.split('/')[-1]
    if not os.path.exists(o): continue
    t=pd.read_csv(o); x=f.loc[j]
    if k=='cpu': q=pd.to_numeric(t['EpochTime'],errors='coerce').dropna(); q=q[q>1e9]
    else:
        s=t['timestamp']; q=pd.to_datetime(s,errors='coerce') if s.dtype==object else pd.to_datetime(s,unit='s',errors='coerce')
        q=q.dropna().dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dropna().astype('int64')/1e9
        if q.max()>1e12: q=q/1e3
    if len(q)==0: out.append((k,j,p.split('-',1)[1][:20],0,np.nan,np.nan,x.time_end)); continue
    out.append((k,j,p.split('-',1)[1][:20],len(q),(q.min()-x.time_start)/60,(x.time_end-q.max())/60,x.time_end))
o=pd.DataFrame(out,columns='kind job node rows begin lag end'.split()); o['endt']=pd.to_datetime(o.end,unit='s'); o.to_parquet('/tmp/dl/sc/nf_lag.parquet')
print(o[o.kind=='cpu'].assign(begin=o.begin.round(2),lag=o.lag.round(2)).sort_values('endt')[['job','rows','begin','lag','endt']].to_string())
g=o[o.kind=='gpu']; print(g.assign(begin=g.begin.round(2),lag=g.lag.round(2)).sort_values(['endt','node'])[['job','node','rows','begin','lag','endt']].to_string())
c=o[(o.kind=='cpu')&(o.rows>0)]; i=c.groupby('end').lag.agg(['median','min','max','size']); print(i.round(2).assign(t=pd.to_datetime(i.index,unit='s')).to_string()); print('median over incidents',i['median'].median().round(2),'n',len(i))
