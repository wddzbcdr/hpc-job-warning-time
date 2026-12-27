"""Theta, addendum F: collect node-level records from all reduced months, map them to node numbers, read the job table. No link between errors and job ends is made here."""
import pandas as pd, numpy as np, glob
G=[]
for f in sorted(glob.glob('/tmp/alcf/tred/20????.parquet')):
    d=pd.read_parquet(f,filters=[('COMPONENT_TYPE_STRING','in',['rt_node','rt_aries_nic'])]); d=d[(d.ERROR_CATEGORY_STRING!='GHAL_ARIES_INFORMATIONAL')&(d.ERROR_CODE!='65023')]; G.append(d)
D=pd.concat(G,ignore_index=True); x=D.COMPONENT_NAME.str.extract(r'^c(\d+)-(\d+)c(\d+)s(\d+)(?:a\d+)?n(\d+)$').astype('float32'); ok=x.notna().all(axis=1); print('records',len(D),'without a node name',int((~ok).sum())); D=D[ok]; x=x[ok].astype(int); D['nid']=(x[1]*12+x[0])*192+x[2]*64+x[3]*4+x[4]; D['nic']=D.COMPONENT_TYPE_STRING=='rt_aries_nic'
c=D.ERROR_CATEGORY_STRING.str.replace('GHAL_ARIES_','').str.replace('_ERRORS','').str.replace('_ERROR',''); D['key']=np.where(D.nic,'NIC ','')+c+' '+D.ERROR_CODE.astype(str); D['job']=pd.to_numeric(D.COBALT_JOBID,errors='coerce')
D=D[['nid','t','log','key','fatal','job','n']].sort_values(['nid','t']).reset_index(drop=True); D['key']=D.key.astype('category'); D.to_parquet('/tmp/alcf/red/theta_node.parquet'); print('kept',len(D),'months',len(G),'nodes',D.nid.nunique()); print(D.groupby('fatal').size().to_dict())
C=['COBALT_JOBID','START_TIMESTAMP','END_TIMESTAMP','LOCATION','NODES_USED','WALLTIME_SECONDS','QUEUE_NAME','USERNAME_GENID','EXIT_STATUS']; J=pd.concat([pd.read_csv(f,usecols=C) for f in sorted(glob.glob('/tmp/alcf/dl/ANL-ALCF-DJC-THETA_*.csv.gz'))])
for a,b in (('START_TIMESTAMP','a'),('END_TIMESTAMP','e')): J[b]=(pd.to_datetime(J[a].str.slice(0,19))-pd.Timestamp(0)).dt.total_seconds()
print('rows',len(J),'repeated job ids',int(J.COBALT_JOBID.duplicated().sum())); J=J.sort_values('e').drop_duplicates('COBALT_JOBID',keep='last'); J['cut']=J.LOCATION.astype(str).str.len()>=2047; J=J.drop(columns=['START_TIMESTAMP','END_TIMESTAMP']).sort_values('a').reset_index(drop=True); J.to_parquet('/tmp/alcf/red/theta_jobs.parquet'); print('jobs',len(J),'ends before start',int((J.e<J.a).sum()))
