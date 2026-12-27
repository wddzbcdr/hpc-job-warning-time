"""Addendum A on MIT Supercloud: last sample of each NODE_FAIL job's own CPU and GPU series against the recorded end."""
import pandas as pd, numpy as np, json, os, ssl, urllib.request, concurrent.futures as cf, io
ctx=ssl.create_default_context(cafile=os.path.expanduser('~/.ccr/ca-bundle.crt')); R=json.load(open('/tmp/dl/sc/nf_files.json')); os.makedirs('/tmp/dl/sc/nf',exist_ok=True)
def g(k):
    o='/tmp/dl/sc/nf/'+k.split('/')[-3]+'_'+k.split('/')[-1]
    if not os.path.exists(o):
        b=urllib.request.urlopen('https://mit-supercloud-dataset.s3.amazonaws.com/'+k,timeout=60,context=ctx).read(); open(o,'wb').write(b)
    return o
K=[x[2] for x in R if x[2].endswith('timeseries.csv') or '/gpu/' in x[2]]
K=[k for k in K if not k.endswith('-summary.csv')]
with cf.ThreadPoolExecutor(16) as ex: F=list(ex.map(g,K))
d=pd.read_csv('/tmp/dl/sc/slurm-log.csv',low_memory=False); f=d[d.state==7].set_index('id_job'); out=[]
for x,o in zip([r for r in R if r[2] in K],F):
    try: t=pd.read_csv(o)
    except Exception as e: print(o,e); continue
    c=[a for a in t.columns if 'time' in a.lower() or 'epoch' in a.lower()]; j=f.loc[x[1]]
    if len(t)==0: out.append((x[0],x[1],0,None,None,j.time_start,j.time_end,c)); continue
    q=pd.to_numeric(t[c[0]],errors='coerce'); q=q.dropna() if q.notna().any() else pd.to_datetime(t[c[0]],errors='coerce').dropna().astype('int64')/1e9
    out.append((x[0],x[1],len(t),q.min(),q.max(),j.time_start,j.time_end,c))
o=pd.DataFrame(out,columns='kind job rows first last start end cols'.split()); o['lag_min']=((o.end-o['last'].astype(float))/60).round(2); o['begin_min']=((o['first'].astype(float)-o.start)/60).round(2); o['endt']=pd.to_datetime(o.end,unit='s'); print(o[['kind','job','rows','begin_min','lag_min','endt','cols']].sort_values(['endt','kind']).to_string()); o.drop(columns='cols').to_parquet('/tmp/dl/sc/nf_lag.parquet')
