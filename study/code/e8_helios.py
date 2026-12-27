"""Addendum W: how long had the interrupted jobs run on Helios (four Slurm clusters for deep learning, April to September 2020)? Job tables only, times by the recorded end.
Input: data.zip of github.com/S-Lab-System-Group/HeliosData. usage: e8_helios.py DATA_ZIP OUT_DIR"""
import sys, zipfile, io, numpy as np, pandas as pd
z=zipfile.ZipFile(sys.argv[1]); O=sys.argv[2]; D=[]; N={}
for n in z.namelist():
    if n.endswith('cluster_log.csv') and '__MACOSX' not in n:
        d=pd.read_csv(io.BytesIO(z.read(n)),usecols=['job_id','gpu_num','cpu_num','node_num','state','start_time','end_time']); d['cluster']=n.split('/')[-2]; N[d.cluster.iloc[0]]=len(d); D.append(d[d.state=='NODE_FAIL'])
d=pd.concat(D,ignore_index=True); d['a'],d['e']=pd.to_datetime(d.start_time),pd.to_datetime(d.end_time); d['run']=(d.e-d.a).dt.total_seconds()/60; d=d.sort_values(['cluster','e']).reset_index(drop=True)
d['inc']=((d.cluster!=d.cluster.shift())|((d.e-d.e.shift()).dt.total_seconds()>1800)).cumsum(); d[['cluster','job_id','gpu_num','node_num','a','e','run','inc']].to_csv(O+'/helios_jobs.csv',index=False); rng=np.random.default_rng(0); out=[]
def one(x,nm):
    r=dict(group=nm,jobs=len(x),incidents=x.inc.nunique())
    for m in (5,15,30,60): v=(x.run>=m).groupby(x.inc).mean().values; b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]; r[f'inc{m}'],r[f'lo{m}'],r[f'hi{m}']=v.mean(),*np.quantile(b,[.025,.975])
    out.append(r)
one(d,'all'); one(d[d.gpu_num>0],'GPU jobs'); one(d[d.gpu_num==0],'CPU jobs'); [one(x,c) for c,x in d.groupby('cluster')]
R=pd.DataFrame(out); R.to_csv(O+'/helios.csv',index=False); print(N,sum(N.values())); print(R.round(3).to_string())
