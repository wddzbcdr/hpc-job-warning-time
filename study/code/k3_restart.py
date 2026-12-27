"""Exploratory, selection period only: does the next similar job of the same user fail again after a node failure, and does it depend on memory use?"""
import glob, numpy as np, pandas as pd
P='/tmp/work/fresco/'; cut=pd.Timestamp('2016-03-27').timestamp(); L=pd.read_parquet(P+'k_losses.parquet'); d=pd.read_parquet(P+'S_all.parquet',columns=['jid','user','q','sub','a','e','nh','st','n']); J=d.drop_duplicates('jid'); J=J[J.e<cut].copy(); J['st']=J.st.astype(str); J['q']=J.q.astype(str)
units=np.sort(pd.read_parquet(P+'S_all.parquet',columns=['host']).host.unique()); w=L.assign(host=units[L.unit.values],loss=L.index)[['host','job','S','loss']]; R=[]   # rows of the failing host and job 15 to 90 min before the loss
for x in sorted(glob.glob(P+'feat/*.parquet')):
    r=pd.read_parquet(x,columns=['t','host','jid','memc','mem']).merge(w,left_on=['host','jid'],right_on=['host','job']); R.append(r[(r.S-r.t).between(15*60,90*60)])
m=pd.concat(R).groupby('loss')[['memc','mem']].max(); L['memc']=m.memc.reindex(L.index); L['memnc']=m.mem.reindex(L.index)
f=J[J.st=='NODE_FAIL'].merge(L.groupby('job').memc.max().rename('memc'),left_on='jid',right_index=True,how='left'); f['full']=np.where(f.memc.isna(),'no row',np.where(f.memc>=15.5,'full','not full')); K=J.sort_values('a'); g={k:v for k,v in K.groupby(['user','nh','q'])}
def near(r,after):
    v=g[(r.user,r.nh,r.q)]; v=v[(v.a>=r.e-60)&(v.a<=r.e+86400)] if after else v[(v.e<=r.a+60)&(v.e>=r.a-86400)]; return (v.st.iloc[0] if after else v.st.iloc[-1]) if len(v) else 'none'
f['next']=[near(r,True) for r in f.itertuples()]; f['prev']=[near(r,False) for r in f.itertuples()]; f['mon']=pd.to_datetime(f.e,unit='s').dt.strftime('%Y-%m')
for c in ('next','prev'): t=pd.crosstab(f.full,f[c]); print(c,'counts'); print(t.to_string()); u=t.drop(columns='none',errors='ignore'); print(u.div(u.sum(1),axis=0).round(3).to_string())
print('all jobs',J.st.value_counts(normalize=True).round(4).to_dict()); print('node-failure jobs',len(f),'users',f.user.nunique(),'top users share',f.user.value_counts(normalize=True).head(5).round(3).to_dict()); print(f.groupby('full').user.agg(['size','nunique']).to_string())
w=f[f.next!='none'].copy(); w['again']=w.next=='NODE_FAIL'; w['run']=(w.e-w.a)/3600
print('next similar jobs',len(w),'again NODE_FAIL %.4f'%w.again.mean(),'| completed %.4f'%(w.next=='COMPLETED').mean(),'| one value per user %.4f'%w.again.groupby(w.user).mean().mean())
print('by run time of the failed job: under an hour %.4f of %d, an hour or more %.4f of %d'%(w.again[w.run<1].mean(),(w.run<1).sum(),w.again[w.run>=1].mean(),(w.run>=1).sum()))
