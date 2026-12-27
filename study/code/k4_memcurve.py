"""Exploratory, selection period only: memory use of the failing host by time before the loss, against all hosts at the same time and against other hosts of the same job."""
import glob, numpy as np, pandas as pd
P='/tmp/work/fresco/'; cut=pd.Timestamp('2016-03-27').timestamp(); d=pd.read_parquet(P+'S_all.parquet',columns=['host']); units=np.sort(d.host.unique()); L=pd.read_parquet(P+'k_losses.parquet'); L['host']=units[L.unit.values]; L=L[L.S<cut]; R=[]; BG=[]
for f in sorted(glob.glob(P+'feat/*.parquet')):
    if f[-15:-8]>'2016-03': break
    r=pd.read_parquet(f,columns=['t','host','jid','memc','mem']); g=r.assign(slot=r.t//1800,full=r.memc>=15.8,full2=r.memc>=15,big=r.mem>=14).groupby('slot')[['full','full2','big']].mean(); x=r[r.host.isin(L.host)].merge(L[['host','job','S','inc','nodes','a']],left_on=['host','jid'],right_on=['host','job']); x['lead']=(x.S-x.t)/60; x=x[(x.lead>=0)&(x.lead<=720)]; x['slot']=x.t//1800; x=x.join(g.add_prefix('all_'),on='slot'); R.append(x)
R=pd.concat(R); R.to_parquet(P+'k4_curve.parquet'); R['full']=R.memc>=15.8; R['full2']=R.memc>=15; R['big']=R.mem>=14; b=[0,15,30,60,90,120,180,240,360,540,720]; R['bin']=pd.cut(R.lead,b,right=False)
i=R.groupby(['bin','inc'],observed=True)[['full','all_full','full2','all_full2','big','all_big']].mean().groupby('bin',observed=True).agg('mean'); n=R.groupby('bin',observed=True).inc.nunique(); print(i.assign(incidents=n,ratio=i.full/i.all_full,ratio2=i.full2/i.all_full2,ratio_big=i.big/i.all_big).round(3).to_string())
s=R[R.lead<120]; q=s.groupby('job').agg(full=('full','max'),nodes=('nodes','first')); print('jobs with a full host in the last 2 h',q.full.mean().round(3),'by size',q.groupby(pd.cut(q.nodes,[0,1,4,16,64,1e5])).full.agg(['mean','size']).round(3).to_string())
