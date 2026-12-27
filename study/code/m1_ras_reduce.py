"""Mira RAS events, one file: keep the fields needed to tie an event to a time, a place, a job and an action; drop message texts (one example per MSG_ID is kept apart).
Text fields lose blanks at both ends (from 2013-09-15 to 2013-11-13 the log writes 'FATAL   '), and times may have no fraction of a second (addendum AC).
usage: m1_ras_reduce.py FILE [FOLDER]"""
import sys, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, time, os
f=sys.argv[1]; D=sys.argv[2] if len(sys.argv)>2 else '/tmp/alcf/red'; o=D+'/'+os.path.basename(f).split('.')[0]; os.makedirs(D,exist_ok=True); t=time.time(); W=None; EX={}; n=0
for c in pd.read_csv(f,chunksize=1_500_000,dtype=str,low_memory=False,on_bad_lines='skip',encoding_errors='replace'):
    c.columns=[x.strip().upper() for x in c.columns]
    if n==0: print(os.path.basename(f),list(c.columns),flush=True); print(c.head(3).to_dict('records'),flush=True)
    for m,x in c.drop_duplicates('MSG_ID').set_index('MSG_ID').MESSAGE.items(): EX.setdefault(m,x)
    k=[x for x in ('RECID','MSG_ID','CATEGORY','COMPONENT','SEVERITY','EVENT_TIME','JOBID','BLOCK','LOCATION','COUNT','CTLACTION') if x in c.columns]; d=c[k].apply(lambda x: x.str.strip()); d['t']=pd.to_datetime(d.pop('EVENT_TIME').str.strip(),format='ISO8601'); d['JOBID']=pd.to_numeric(d.JOBID,errors='coerce'); d['COUNT']=pd.to_numeric(d.COUNT,errors='coerce'); d['RECID']=pd.to_numeric(d.RECID,errors='coerce')
    b=pa.Table.from_pandas(d,preserve_index=False); 
    if W is None: S=b.schema; W=pq.ParquetWriter(o+'.parquet',S,compression='zstd')
    W.write_table(b.cast(S)); n+=len(d)
W.close(); pd.Series(EX,name='example').rename_axis('MSG_ID').to_frame().to_parquet(o+'_msg.parquet'); print(os.path.basename(f),n,'events',round(time.time()-t),'s',round(os.path.getsize(o+'.parquet')/1e6),'MB',flush=True)
