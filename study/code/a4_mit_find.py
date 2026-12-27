"""Addendum A on MIT Supercloud: find the time series of the NODE_FAIL jobs (public bucket)."""
import pandas as pd, re, ssl, os, sys, urllib.request, concurrent.futures as cf, json
ctx=ssl.create_default_context(cafile=os.path.expanduser('~/.ccr/ca-bundle.crt')); B='https://mit-supercloud-dataset.s3.amazonaws.com/?list-type=2&max-keys=20&prefix=datacenter-challenge/202201/'
d=pd.read_csv('/tmp/dl/sc/slurm-log.csv',low_memory=False); f=d[d.state==7].copy(); print(len(f),'jobs; nodes',f.nodelist.nunique(),'ends',f.time_end.nunique())
def q(a):
    k,i,j=a
    for r in range(4):
        try: s=urllib.request.urlopen(f'{B}{k}/{i:04d}/{j}',timeout=25,context=ctx).read().decode(); break
        except Exception as e: s=''
    return [(k,j,x,int(y)) for x,y in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>',s,flags=re.S)]
job=[(k,i,j) for k in ('cpu','gpu') for i in range(100) for j in f.id_job]
with cf.ThreadPoolExecutor(48) as ex: R=[y for x in ex.map(q,job) for y in x]
json.dump(R,open('/tmp/dl/sc/nf_files.json','w')); r=pd.DataFrame(R,columns='kind job key size'.split()); print(r.groupby('kind').agg(files=('key','size'),jobs=('job','nunique'),mb=('size',lambda x: round(x.sum()/1e6,1)))); print(r.head(8).to_string())
print(f.assign(end=pd.to_datetime(f.time_end,unit='s'),dur=((f.time_end-f.time_start)/60).round(1))[['id_job','nodelist','end','dur','job_type','gres_used']].sort_values('end').to_string())
