"""Of the node events that an alert catches 15 (5, 30, 60) to 90 minutes before the label: how many nodes had already lost their heartbeat when the last (and the first) of these alerts was raised? Marconi100 test blocks; heartbeat data needed.
"Confirmed": the node also came back with a new boot time and no job completed on it between the last heartbeat + 5 minutes and the label (addendum AB), so the silence was not a gap in the collection.
Also: what the counts look like when the lead is measured to the loss for the events that are losses."""
import sys, json, numpy as np, pandas as pd; sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
T='/tmp/work/tables/marconi100_'; ev=pd.read_parquet(T+'events.parquet'); b=pd.read_parquet('/tmp/work/b7_event_loss.parquet'); print('same order',len(ev)==len(b) and np.allclose(ev.t.values,b.L.values))
from ai1_alive import Alive; alive=Alive('/tmp/work'); b['alive']=[alive(n,S,L) for n,S,L in zip(b.n,b.S,b.L)]; print('silences before a label',int((b.S.notna()&(b.lag<=45)).sum()),'with a new boot time',int((b.S.notna()&(b.lag<=45)&b.newboot).sum()),'of these alive after the last heartbeat',int((b.S.notna()&(b.lag<=45)&b.newboot&b.alive).sum())); b['newboot']=b.newboot&~b.alive
n2u=dict(zip(*json.load(open('/tmp/work/n2u.json')))); b['unit']=b.n.map(n2u); k=ev.assign(t=ev.t.astype('int64'))[['unit','t']].merge(b.assign(t=b.L.astype('int64'))[['unit','t','S','lag','hb','newboot']],on=['unit','t'],how='left'); assert len(k)==len(ev); print('matched',k.hb.notna().mean()); ev['loss']=np.where(k.lag.values<=45,k.S.values,np.nan); ev['hb']=k.hb.fillna(False).values.astype(bool); ev['newboot']=(k.newboot.fillna(False).values.astype(bool)) & ev.loss.notna().values; ev=ev[(ev.m>0)&(ev.block>=153)].copy(); ev['mom']=jc.incidents(ev.t.values)
print('events',len(ev),'with heartbeat data',int(ev.hb.sum()),'silent at the label within 45 min',int(ev.loss.notna().sum()),'by moment',ev[ev.loss.notna()].mom.nunique(),'of',ev.mom.nunique()); R=[]
for s in (0,1,2):
    A=pd.read_parquet(f'{T}alerts_seed{s}.parquet'); A=A[A.part=='t']
    for (m,bud),g in A.groupby(['set','budget']):
        g=g[['unit','t']].drop_duplicates().sort_values(['unit','t']); by={u:x.t.values for u,x in g.groupby('unit')}
        for lead in (5,15,30,60):
            hit=late=first=hb=conf=0; moms=set(); dm=set(); cm=set()
            for u,L,S,h,mo,nb in ev[['unit','t','loss','hb','mom','newboot']].itertuples(index=False):
                t=by.get(u); 
                if t is None: continue
                w=t[(t>=L-5400)&(t<=L-60*lead)]
                if not len(w): continue
                hit+=1; moms.add(mo); hb+=h; dead=S==S and w[0]>S; first+=dead; late+=(S==S and w[-1]>S)
                if dead: dm.add(mo); conf+=nb; cm.update([mo] if nb else [])
            R.append(dict(seed=s,model=m,budget=bud,lead=lead,hits=hit,moments=len(moms),with_hb=hb,dead_first=first,dead_last=late,dead_moments=len(dm),confirmed_first=conf,confirmed_moments=len(cm)))
R=pd.DataFrame(R); R.to_csv('/tmp/work/new/views/s8c_dead_hits.csv',index=False); print(R[R.budget.isin([1,5])].groupby(['budget','model','lead'])[['hits','moments','with_hb','dead_first','dead_last','dead_moments','confirmed_first','confirmed_moments']].mean().round(1).to_string())
