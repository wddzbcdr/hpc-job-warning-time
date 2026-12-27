"""One folder with every table the example scripts of the toolkit read (written once from the tables exported earlier).
job numbers are the same in the alert, loss and job tables of a system; units: number of scorable units the job holds."""
import json, glob, shutil, numpy as np, pandas as pd, sys
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
D='/tmp/work/'; T=D+'tables/'; say=lambda *x: print(*x,flush=True)
for s in ('mira','theta'):
    A=pd.read_parquet(f'{D}anyunit/{s}_alerts.parquet'); M=pd.read_parquet(f'{D}anyunit/{s}_losses.parquet'); J=pd.read_parquet(f'{D}anyunit/{s}_jobs.parquet'); meta=json.load(open(f'{D}x2_{s}_meta.json')); R=pd.read_parquet(f'{D}x2_{s}_losses.parquet').sort_values('S',ignore_index=True)
    L=R.drop_duplicates(['a','E','nodes'],ignore_index=True).merge(M[['S','unit','a','nodes','job','units']],on=['S','unit','a','nodes'],how='left'); miss=L.job.isna().values; L.loc[miss,'job']=-2-np.arange(miss.sum()); L.loc[miss,'units']=np.ceil(L.nodes[miss]/(32 if s=='mira' else 1)); L=L.astype({'job':int,'units':int}); assert len(L)==len(R.drop_duplicates(['a','E','nodes']))     # a loss whose job is not in the job table keeps a number of its own
    ev=pd.read_parquet(f'{D}x2_{s}_events.parquet'); ev['job']=jc.job_share(ev.t.values,ev.unit.values,R)[1]      # did the event hit a job (all failing units of all lost jobs)
    A.to_parquet(f'{T}{s}_alerts.parquet'); L[['job','S','unit','a','E','nodes','units']].to_parquet(f'{T}{s}_losses.parquet'); J.assign(job=np.arange(len(J)))[(J.nodes>0)&(J.e>J.a)][['job','a','e','nodes','units']].to_parquet(f'{T}{s}_jobs.parquet'); ev.to_parquet(f'{T}{s}_events.parquet'); json.dump(meta,open(f'{T}{s}_meta.json','w')); say(s,'alerts',len(A),'lost jobs',len(L),'without a job row',int(miss.sum()),'jobs',len(J),'events that hit a job',round(ev.job.mean(),4))
# Marconi100
rows=pd.read_parquet(D+'x3_job_rows.parquet'); held=rows.groupby('job').unit.nunique(); key=rows.drop_duplicates(['unit','a']).set_index(['unit','a']).job; blocks=pd.read_parquet(D+'x1_blocks.parquet'); U=int(round(blocks.set_index('block').units.mean())); NODES=rows.unit.nunique()
bl=pd.read_parquet(D+'x1_busy_losses.parquet'); jl=pd.read_parquet(D+'x1_job_losses.parquet').rename(columns={'job':'record'}); jl['job']=key.reindex(pd.MultiIndex.from_frame(jl[['unit','a']])).values; say('job losses without a job row',int(jl.job.isna().sum()),'of',len(jl))
for d,n in ((bl,'busy_losses'),(jl,'job_losses')):
    d=d[d.a.notna()].copy(); d['job']=d.job.fillna(-1); miss=(d.job<0).values; d.loc[miss,'job']=-2-np.arange(miss.sum()); d['job']=d.job.astype(int); d['units']=held.reindex(d.job).fillna(1).values*U/NODES     # expected number of scorable units among the nodes of the job
    d.drop(columns=[c for c in ('inc',) if c in d]).to_parquet(f'{T}marconi100_{n}.parquet'); say(n,len(d),list(d.columns))
blocks.to_parquet(T+'marconi100_blocks.parquet'); rows.to_parquet(T+'marconi100_job_rows.parquet'); shutil.copy(D+'x1_events.parquet',T+'marconi100_events.parquet'); shutil.copy(D+'x3_jobs_all.parquet',T+'marconi100_jobs.parquet')
for s in (0,1,2): shutil.copy(f'{D}x1_alerts_seed{s}.parquet',f'{T}marconi100_alerts_seed{s}.parquet'); shutil.copy(f'{D}x3_jobs_seed{s}.parquet',f'{T}marconi100_alert_jobs_seed{s}.parquet')
# Stampede: learned models only
P=D+'fresco/'; d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','nh','st','last']); held=d.drop_duplicates(['jid','host']).groupby('jid').size(); d['last']=d.groupby('jid')['last'].transform('max'); J=d.drop_duplicates('jid').set_index('jid'); del d; J['nodes']=J.nh.fillna(1).clip(lower=1); J['units']=held
sl=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(sl.index.min()*600),float(sl.index.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0); N=int(sl[(sl.index*600>=c30)&(sl.index*600<cut)].median()); N2=int(sl[(sl.index*600>=cut)].median())
K=pd.read_parquet(P+'k_losses.parquet'); K['units']=held.reindex(K.job).values; K.rename(columns={'e':'E'})[['job','S','unit','a','E','nodes','units']].to_parquet(T+'stampede_losses.parquet')
q=J[J.st.astype(str)=='NODE_FAIL']; s=K.sort_values('S').drop_duplicates('job').set_index('job').S.reindex(q.index).values; AL=pd.DataFrame(dict(job=q.index,a=q.a.values.astype(float),nodes=q.nodes.values,S=np.where(np.isnan(s),q['last'].values.astype(float),s))); AL=AL[AL.S>AL.a]; AL.to_parquet(T+'stampede_lost_jobs.parquet')
J=J[(J.e>J.a)&(J.nodes>0)]; J.reset_index().rename(columns={'jid':'job'})[['job','a','e','nodes','units']].to_parquet(T+'stampede_jobs.parquet'); z=pd.read_pickle(P+'m2_alerts.pkl'); out=[]
for part,c in z.items():
    for k,g in c.items(): s_,b,m=k.split('|'); out.append(g[['t','unit','job']].assign(part=part,seed=int(s_),budget=float(b),model=m,nodes=J.nodes.reindex(g.job.values).values))
pd.concat(out,ignore_index=True).to_parquet(T+'stampede_alerts.parquet'); json.dump(dict(t0=t0,t1=t1,start=c30,cut=cut,n_units=N,n_units_later=N2),open(T+'stampede_meta.json','w')); say('stampede units',N,N2,'losses',len(K),'lost jobs',len(AL),'jobs',len(J))
