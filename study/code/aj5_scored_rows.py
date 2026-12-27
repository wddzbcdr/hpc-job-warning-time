"""How many half-hourly rows of Stampede did the trees of addendum V score (z6_when_deploy.py)? All rows after the first 30% of the period."""
import glob, json, pandas as pd
start=json.load(open('/mnt/project-files/paper2/data/tables/stampede_meta.json'))['start']; n=0
for f in sorted(glob.glob('/tmp/work/fresco/feat/*.parquet')): n+=int((pd.read_parquet(f,columns=['t']).t>=start).sum())
print('rows',n)
