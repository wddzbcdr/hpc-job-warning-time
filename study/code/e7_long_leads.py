"""Share of incidents in which the interrupted jobs were already running x minutes before the loss, for leads from 1 minute to 3 days (same data and averaging as e3, e4 and e6). The rest had not started: a warning that early concerns the next job."""
import numpy as np, pandas as pd
X=np.unique(np.round(np.r_[1,2,3,5,7,10,15,20,30,45,60,90,120,180,240,360,480,720,1080,1440,2160,2880,4320])); s=lambda x:(x-pd.Timestamp('1970-01-01')).dt.total_seconds(); U={}; rng=np.random.default_rng(0)
b=pd.read_parquet('/tmp/work/s3_base.parquet'); r=b.S.where(b.S.notna(),b.e); U['Marconi100']=pd.DataFrame(dict(end=b.e,R=((r-b.a)/60).clip(lower=0)))
j=pd.read_parquet('/tmp/work/tables/mira_losses.parquet'); U['Mira']=pd.DataFrame(dict(end=j.S,R=((j.S-j.a)/60).clip(lower=0)))  # incidents by loss time, as in the rest of the paper
t=pd.read_parquet('/tmp/work/tables/theta_losses.parquet'); U['Theta']=pd.DataFrame(dict(end=t.S,R=(t.S-t.a)/60))
k=pd.read_parquet('/tmp/work/fresco/k_losses.parquet').drop_duplicates('job'); print(list(k.columns)); U['Stampede']=pd.DataFrame(dict(end=k.S,R=(k.S-k.a)/60))
out=[]
for n,q in U.items():
    q=q[q.R.notna()].sort_values('end'); inc=(q.end.diff()>1800).cumsum().values
    for x in X:
        f=pd.Series((q.R>=x).values.astype(float)).groupby(inc).mean().values; bs=f[rng.integers(0,len(f),(2000,len(f)))].mean(1); out.append(dict(system=n,minutes=x,incidents=len(f),running=f.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975)))
O=pd.DataFrame(out); O.to_csv('/tmp/work/e7_long_leads.csv',index=False); print((100*O.pivot(index='minutes',columns='system',values='running')).round(1).to_string()); print(O.groupby('system').incidents.first().to_dict())
