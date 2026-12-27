"""Tables for a robustness run: on Mira a loss is the loss of one task (start, nodes and end of the task that the fatal event names) instead of the whole job."""
import pandas as pd, numpy as np
l=pd.read_parquet('/tmp/work/tables/mira_losses.parquet'); h=pd.read_parquet('/tmp/work/h3_mira_task.parquet'); off=round((h.S.min()-l.S.min())); print('offset',off,pd.Timestamp(off,unit='s'))
h=h.assign(ks=(h.S-off).round(1)).sort_values('ks'); k=pd.merge_asof(l.sort_values('S').assign(ks=lambda d:d.S.round(1)),h[['ks','TA','TE','tn','JA','jn']],on='ks',direction='nearest',tolerance=1.0)
for c in ('TA','TE','JA'): k[c]-=off
print('matched',k.TA.notna().mean(),'job start equal',(abs(k.a-k.JA)<2).mean(),'nodes equal',(k.nodes==k.jn).mean())
f=(k.tn/k.nodes).clip(upper=1).fillna(1); k['units']=np.maximum(k.units*f,1); k['a']=np.maximum(k.a,k.TA.fillna(k.a)); k['nodes']=np.minimum(k.nodes,k.tn.fillna(k.nodes)); k['E']=k.TE.fillna(k.E); print('lost work',(((l.S-l.a)*l.nodes).sum()/3600).round(),'->',(((k.S-k.a)*k.nodes).sum()/3600).round()); k[l.columns].to_parquet('/tmp/work/tables_task/mira_losses.parquet')
