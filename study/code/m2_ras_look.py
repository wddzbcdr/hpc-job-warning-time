import pandas as pd
d=pd.read_parquet('/tmp/alcf/red/ANL-ALCF-RE-MIRA_20200101_20201231.parquet'); x=pd.read_parquet('/tmp/alcf/red/ANL-ALCF-RE-MIRA_20200101_20201231_msg.parquet').example
print(d.t.min(),d.t.max(),len(d)); print(d.SEVERITY.value_counts(dropna=False).to_dict()); print(d.groupby('SEVERITY').agg(n=('t','size'),job=('JOBID',lambda s:s.notna().sum()),block=('BLOCK',lambda s:s.notna().sum()),loc=('LOCATION',lambda s:s.notna().sum()),act=('CTLACTION',lambda s:s.notna().sum())))
print(d[d.SEVERITY=='FATAL'].CTLACTION.value_counts(dropna=False).head(20).to_dict()); print(d[d.SEVERITY!='FATAL'].CTLACTION.value_counts(dropna=False).head(20).to_dict())
g=d.groupby(['SEVERITY','CATEGORY','COMPONENT','MSG_ID']).agg(n=('t','size'),days=('t',lambda s:s.dt.date.nunique()),job=('JOBID',lambda s:s.notna().mean()),act=('CTLACTION',lambda s: s.dropna().iloc[0] if s.notna().any() else '')).reset_index().sort_values(['SEVERITY','n'],ascending=[True,False])
g['msg']=g.MSG_ID.map(x).astype(str).str.replace('\n',' ').str[:150]
for s in ('FATAL','WARN'): print(s); print(g[g.SEVERITY==s].head(32).drop(columns='SEVERITY').to_string(index=False,max_colwidth=150))
