"""Addendum J: how late does Slurm end a job after its node fell silent? Single-node jobs of Stampede (or Anvil), samples every 10 minutes (1 minute).
usage: j1_clock.py S|A"""
import sys, glob, numpy as np, pandas as pd
TAG=sys.argv[1]; STEP={'S':600,'A':60}[TAG]; P='/tmp/work/fresco/'
J=pd.concat([pd.read_parquet(f).assign(m=f.split('_')[1]) for f in sorted(glob.glob(f'{P}{TAG}_*_jobs.parquet'))]); K=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{P}{TAG}_*_jh.parquet'))])
J['st']=J.st.astype(str); print('jobs',J.jid.nunique(),'months',J.m.nunique(),'to',J.m.max()); J=J.sort_values('m').drop_duplicates('jid')
K=K.groupby(['jid','host']).agg(first=('first','min'),last=('last','max'),n=('n','sum')).reset_index(); d=K.merge(J,on='jid'); d['run']=(d.e-d.a)/60; d['D']=(d.e-d['last'])/60; d.to_parquet(f'{P}{TAG}_all.parquet')
print('NODE_FAIL jobs',(J.st=='NODE_FAIL').sum(),'by nodes',J[J.st=='NODE_FAIL'].nh.value_counts().head(5).to_dict())
one=d[(d.nh==1)&(d.run>=30)&(d.n>=2)]; f=one[one.st=='NODE_FAIL'].sort_values('e').reset_index(drop=True); c=one[one.st.isin(['COMPLETED','TIMEOUT'])]; f['inc']=np.r_[0,np.cumsum(np.diff(f.e)>1800)]; print('primary sample: jobs',len(f),'incidents',f.inc.nunique())
rng=np.random.default_rng(0); rows=[]; g={m:(np.log(v.run.values),v.D.values) for m,v in c.groupby('m')}
for r in f.itertuples():
    if r.m not in g: continue
    lr,D=g[r.m]; i=np.flatnonzero(np.abs(lr-np.log(r.run))<=np.log(2)); i=i if len(i)<=20 else rng.choice(i,20,replace=False); rows+=[(r.inc,x) for x in D[i]]
c=pd.DataFrame(rows,columns=['inc','D']); V=1.2*STEP/60; H=STEP/120; I=f.groupby('inc').D.median(); vi=f.groupby('inc').D.apply(lambda x:(x>=V).mean()); vc=c.groupby('inc').D.apply(lambda x:(x>=V).mean()).reindex(vi.index); k=np.arange(len(vi))
bs=[(lambda i:(vi.values[i].mean(),np.nanmean(vc.values[i]),np.median(I.values[i])))(rng.choice(k,len(k))) for _ in range(4000)]; q=np.quantile(np.array(bs),[.025,.975],axis=0); dq=np.quantile([a-b for a,b,_ in bs],[.025,.975])
print('visible loss (D>=%.1f min): node-fail %.3f (%.2f-%.2f), matched controls %.3f (%.2f-%.2f), difference %.3f (%.2f-%.2f)'%(V,vi.mean(),*q[:,0],vc.mean(),*q[:,1],vi.mean()-vc.mean(),*dq))
print('median D over incidents %.2f (%.2f-%.2f)'%(I.median(),*q[:,2]),'10-90%',I.quantile([.1,.25,.75,.9]).round(1).to_list()); w=f[f.D>=V].groupby('inc').D.median()-H; b=[np.median(rng.choice(w.values,len(w))) for _ in range(4000)]
print('lag of visible losses (D-%.1f): incidents %d, median %.2f (%.2f-%.2f)'%(H,len(w),w.median(),*np.quantile(b,[.025,.975])),'10-90%',w.quantile([.1,.25,.75,.9]).round(1).to_list(),'share <=20 min',round(float((w<=20).mean()),3)); print('histogram of D, minutes',np.histogram(I,[-1e9,0,5,10,12,15,20,25,30,45,60,120,360,1440,1e9]))
f.to_parquet(f'{P}{TAG}_primary.parquet')
m=d[(d.nh>1)&(d.run>=30)&(d.n>=2)]; h=m[m.st=='NODE_FAIL'].groupby('jid').agg(e=('e','first'),lo=('last','min'),hi=('last','max'),seen=('host','size'),nh=('nh','first')); h['D']=(h.e-h.lo)/60; h['gap']=(h.hi-h.lo)/60; print('multi-node jobs',len(h),'with >=2 hosts seen',(h.seen>1).sum(),'one host stops >=10 min before the others',((h.gap>=10)&(h.seen>1)).sum()); q=h[(h.gap>=10)&(h.seen>1)]; print('  their D',q.D.quantile([.1,.25,.5,.75,.9]).round(1).to_list(),' D of the last host',((q.e-q.hi)/60).quantile([.1,.5,.9]).round(1).to_list())
