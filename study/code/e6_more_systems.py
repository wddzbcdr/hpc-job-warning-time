"""Share of incidents whose jobs had run at least 15 minutes, for Eagle (job table) and Stampede (last sample of the failing host)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
e=pd.read_parquet('/tmp/work/e5_eagle.parquet'); s=pd.read_parquet('/tmp/work/fresco/k_losses.parquet').sort_values('S').drop_duplicates('job').drop(columns='inc',errors='ignore'); R=[]  # incidents by the first loss of every job, as in the sample lists
print('Eagle months',sorted(e.month.unique()),'Stampede jobs',len(s))
for n,d in (('Eagle',e),('Stampede',s)):
    c=jc.ceiling(d); print(n); print(c.round(3).to_string(index=False)); r=c[c.lead==15].iloc[0] if 'lead' in c else c.iloc[1]
