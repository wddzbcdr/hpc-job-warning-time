"""Power traces aligned on the last heartbeat S: share of nodes without a reading, share with frozen power (range of the last 3 minutes <= 20 W), and median absolute step between readings, per minute.
One node per incident (first job) for losses that interrupted a job; the unit is the incident. Control: the same nodes 60 min earlier.
usage: p3_power_align.py MONTH..."""
import sys, numpy as np, pandas as pd
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); out=[]
for m in sys.argv[1:]:
    d=pd.read_parquet(f'/tmp/work/p1_{m}.parquet'); d=d[d.kind=='job']
    for u,x in d.groupby('uid'):
        S=x.S.iloc[0]; g=np.arange(-90*3,90*3)*20.; k=np.round((x.t.values-S)/20).astype(int)+270; p=np.full(540,np.nan); q=(k>=0)&(k<540); p[k[q]]=x.p.values[q]
        s=pd.Series(p); rg=s.rolling(9,min_periods=6).max()-s.rolling(9,min_periods=6).min()   # trailing 3 min
        out.append(pd.DataFrame(dict(m=m,uid=u,node=x.node.iloc[0],inc=b.inc[u],minute=np.floor(g/60).astype(int),p=p,step=np.r_[np.nan,np.abs(np.diff(p))],frozen=np.where(rg.isna(),np.nan,rg<=20))))
D=pd.concat(out); n=D.groupby(['m','uid']).p.apply(lambda s:s.iloc[:270].notna().mean()); ok=n[n>.8].reset_index()[['m','uid']]; D=D.merge(ok); print('traces with power before S:',len(ok),'of',len(n),'incidents',D.groupby(['m','inc']).ngroups)
w=D.groupby(['m','inc','node','minute']).agg(miss=('p',lambda s:s.isna().mean()),step=('step','median'),frozen=('frozen','mean'),p=('p','median')).reset_index().groupby(['m','inc','minute']).agg(miss=('miss','mean'),step=('step','mean'),frozen=('frozen','mean'),p=('p','mean')).reset_index()
c=w.groupby('minute').agg(n=('miss','size'),missing=('miss','mean'),frozen=('frozen','mean'),step=('step','median'),power=('p','median')); c['no_change_or_missing']=w.assign(z=np.where(w.miss>.5,1.,w.frozen)).groupby('minute').z.mean()
c.to_parquet('/tmp/work/p3_align.parquet'); print(c.loc[[-85,-70,-60,-45,-30,-20,-15,-10,-8,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,8,10,15,20,30,45,60]].round(3).to_string())
