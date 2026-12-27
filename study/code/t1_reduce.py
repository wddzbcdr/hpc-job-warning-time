"""Theta hardware error log, one month: keep the fields needed and collapse repeats.
Machine check errors carry the processor's own severity bits: UC = uncorrected, PCC = processor context corrupt (the node cannot continue).
Output, one row per (component, category, code, fatal class, job id, minute): first event time and number of raw rows; the first error message of each (category, code) goes to a second file. Only fields and frequencies, no job outcomes.
usage: t1_reduce.py FILE.csv.gz OUTDIR"""
import sys, os, subprocess, pyarrow as pa, pyarrow.csv as pc, pandas as pd, numpy as np
f,out=sys.argv[1:3]; m=os.path.basename(f).split('_')[1][:6]; dst=f'{out}/{m}.parquet'
if os.path.exists(dst): raise SystemExit
C=['ERROR_CODE','ERROR_CATEGORY_STRING','ERROR_MESSAGE','EVENT_TIMESTAMP','LOG_TIMESTAMP','ERROR_MAP_JSON','COMPONENT_NAME','COMPONENT_TYPE_STRING','COBALT_JOBID']; D=pa.dictionary(pa.int32(),pa.string())
p=subprocess.Popen(['gzip','-dc',f],stdout=subprocess.PIPE,bufsize=1<<20)
r=pc.open_csv(p.stdout,read_options=pc.ReadOptions(block_size=1<<25,use_threads=False),convert_options=pc.ConvertOptions(include_columns=C,column_types={'ERROR_CODE':pa.string(),'ERROR_CATEGORY_STRING':D,'ERROR_MESSAGE':D,'EVENT_TIMESTAMP':pa.string(),'LOG_TIMESTAMP':pa.string(),'ERROR_MAP_JSON':pa.string(),'COMPONENT_NAME':D,'COMPONENT_TYPE_STRING':D,'COBALT_JOBID':pa.string()},strings_can_be_null=True)); G=[]; M={}; n=0
K=['COMPONENT_NAME','COMPONENT_TYPE_STRING','ERROR_CATEGORY_STRING','ERROR_CODE','fatal','COBALT_JOBID','minute']
import pyarrow.compute as cp
def fold(x): return x.groupby(K,observed=True,sort=False,dropna=False).agg(t=('t','min'),log=('log','min'),n=('n','sum')).reset_index()
for b in r:
    j=b.column('ERROR_MAP_JSON'); uc=cp.fill_null(cp.match_substring(j,'"UC": 1'),False).to_numpy(zero_copy_only=False); pcc=cp.fill_null(cp.match_substring(j,'"PCC": 1'),False).to_numpy(zero_copy_only=False)
    d=pa.Table.from_batches([b]).drop_columns(['ERROR_MAP_JSON']).to_pandas(); d['fatal']=(uc.astype('i1')+(uc&pcc).astype('i1')); n+=len(d); t=pd.to_datetime(d.EVENT_TIMESTAMP.str.slice(0,19),format='%Y-%m-%d %H:%M:%S',errors='coerce'); d['t']=((t-pd.Timestamp(0)).dt.total_seconds()).fillna(-1).astype('int64'); tl=pd.to_datetime(d.LOG_TIMESTAMP.str.slice(0,19),format='%Y-%m-%d %H:%M:%S',errors='coerce'); d['log']=((tl-pd.Timestamp(0)).dt.total_seconds()).fillna(-1).astype('int64'); d['minute']=d.t//60; d['n']=1
    for a in d.drop_duplicates(['ERROR_CATEGORY_STRING','ERROR_CODE'])[['ERROR_CATEGORY_STRING','ERROR_CODE','ERROR_MESSAGE']].astype(str).itertuples(index=False): M.setdefault((a[0],a[1]),a[2])
    for c in K[:3]: d[c]=d[c].astype(str)
    G.append(fold(d[K+['t','log','n']]))
    if len(G)>=40: G=[fold(pd.concat(G))]
G=fold(pd.concat(G)); G.to_parquet(dst+'.part'); os.rename(dst+'.part',dst); pd.DataFrame([(a,b,c) for (a,b),c in M.items()],columns=['cat','code','msg']).to_parquet(f'{out}/{m}_msg.parquet'); print(m,'raw',n,'kept',len(G),flush=True)
