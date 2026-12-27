"""Which incidents make up the savings of the Mira rule that the net standard picks, and could random units do the same?"""
import sys, json, numpy as np, pandas as pd
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
D='/tmp/work/tables/'; s,rule,H=sys.argv[1],sys.argv[2],float(sys.argv[3]); C=cost(s); W=jc.Window(); m=json.load(open(D+f'{s}_meta.json'))
L=pd.read_parquet(D+f'{s}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values,30); A=pd.read_parquet(D+f'{s}_alerts.parquet'); J=pd.read_parquet(D+f'{s}_jobs.parquet'); g=A[A.rule==rule]
print('alerts',len(g),'on jobs',(g.job>=0).sum(),'units',g.unit.nunique(),'days with alerts',(g.t//86400).nunique())
for part,lo,hi in (('selection',m['t0'],m['cut']),('later',m['cut'],m['t1'])):
    x=g[(g.t>=lo)&(g.t<hi)]; l=L[(L.S>=lo)&(L.S<hi)]; aj=x.loc[x.job>=0,['t','job','nodes']]; n,sp,v=jc.bill(aj,l,C,H*60.,W); v=v[v>0]
    print(part,'alerts',len(x),'notifications',jc.notifications(x.t.values),'extra checkpoints',n,'spent',round(sp),'saved',round(v.sum()),'incidents saved',len(v))
    k=aj.merge(l.drop_duplicates('job')[['job','S','a','unit','inc','nodes']],on='job',suffixes=('','_l')); k['lead_h']=(k.S-k.t)/3600; k['age_h']=(k.t-k.a)/3600; k['run_h']=(k.S-k.a)/3600
    print(k.sort_values(['inc','t'])[['job','nodes','unit','inc','age_h','run_h','lead_h']].round(2).to_string(index=False))
    kk=jc.core._one_per_job(aj,W); print('jobs with extra checkpoints: nodes',kk.nodes.describe().round(0).to_dict())
