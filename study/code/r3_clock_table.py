"""Recording delay of every system in one table: incidents, median with 95% interval (incidents resampled), share at least 5, 15 and 60 minutes late.
Also the share of recorded node failures in which the node had visibly stopped before the recorded end. usage: r3_clock_table.py"""
import numpy as np, pandas as pd
W='/tmp/work/'; R='/mnt/project-files/paper2/results/'; rng=np.random.default_rng(0)
def inc(t,gap=30): t=np.asarray(t,float); o=np.argsort(t,kind='stable'); k=np.empty(len(t),int); k[o]=np.r_[0,np.cumsum(np.diff(t[o])>gap*60)]; return k
per=lambda x,i: pd.Series(np.asarray(x,float)).groupby(np.asarray(i)).median().dropna().values
b0=pd.read_parquet(W+'s3_base.parquet'); print('Marconi100 causes by incident',b0.groupby('cause').inc.nunique().to_dict(),'all',b0.inc.nunique()); b=b0[b0.cause=='silent node']
m,t=(pd.read_parquet(W+f'x2_{s}_losses.parquet').sort_values('S').drop_duplicates(['a','E','nodes']) for s in ('mira','theta')); c=pd.read_csv(R+'cray/h4_failures.csv'); c=c[(c.how=='panic')&(c.day>='01-04')]
p=pd.read_csv(R+'philly/philly_lags.csv'); a=pd.read_parquet(R+'seren/a3_real.parquet'); a=a[~a.glob]
V={'Cray XC30, terminal message':c.lag.values/60,'Philly, end of job attempt':per(p.lag,p.inc),'Mira, end of job':per((m.E-m.S)/60,inc(m.S)),'SURF Lisa, end of job':pd.read_csv(R+'lisa/lisa_incidents.csv').lag.dropna().values,'Theta, end of job':per((t.E-t.S)/60,inc(t.S)),'Seren, end of job':per(a.lag/60,a.inc),'Marconi100, end of job':per((b.e-b.S)/60,b.inc),'Marconi100, monitoring label':per(b.labl+(b.e-b.S)/60,b.inc)}
rows=[]
for k,v in V.items():
    q=np.array([(np.median(x),(x>=5).mean(),(x>=15).mean(),(x>=60).mean()) for x in (rng.choice(v,len(v)) for _ in range(4000))]); lo,hi=np.quantile(q,[.025,.975],axis=0); s=(np.median(v),(v>=5).mean(),(v>=15).mean(),(v>=60).mean()); rows.append(dict(record=k,incidents=len(v),**{n+x:y for n,z in (('',s),('_lo',lo),('_hi',hi)) for x,y in zip(('median','ge5','ge15','ge60'),z)}))
T=pd.DataFrame(rows); T.to_csv(R+'clock/r3_all_systems.csv',index=False); print(T.round(3).to_string())
