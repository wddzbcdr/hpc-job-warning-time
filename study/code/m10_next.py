"""Mira, exploratory: was the hardware already suspect before the interrupted job started? (a) an earlier hardware kill on the same card or board; (b) a WARN on the same card in the day before the start.
Control for (a): same place, start time moved by whole weeks; for (b): the same, and other cards of the same job's node board."""
import numpy as np, pandas as pd, glob
T0=pd.Timestamp('2013-01-01'); j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); L=j.LOCATION_x if 'LOCATION_x' in j else j.LOCATION; j['S']=(j.t-T0).dt.total_seconds(); j['a']=(j.START_TIMESTAMP-T0).dt.total_seconds()
j['card']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d-J\d\d)',expand=False); j['board']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False); j=j.sort_values('S').reset_index(drop=True); off=[s*w*7*86400 for w in (1,2,3,4) for s in (-1,1)]
for lev in ('card','board'):
    g={k:np.sort(x.values) for k,x in j[j[lev].notna()].groupby(lev).S}; q=j[j[lev].notna()]; r=[]
    for d in (1,7,30):
        f=lambda sh: np.array([np.searchsorted(g[p],a+sh-1,'left')>np.searchsorted(g[p],a+sh-d*86400,'left') for p,a in zip(q[lev],q.a)])
        r.append((d,round(f(0).mean(),3),round(np.mean([f(o).mean() for o in off if abs(o)>d*86400+86400] or [np.nan]),4)))
    print(lev,'jobs',len(q),'| earlier hardware kill on the same',lev,'within d days before the start (d, observed, other weeks):',r)
want=set(j.card.dropna()); A=[]
for f in sorted(glob.glob('/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet')):
    if f.endswith('_msg.parquet'): continue
    d=pd.read_parquet(f,columns=['SEVERITY','t','LOCATION','MSG_ID'],filters=[('SEVERITY','==','WARN')]); d['card']=d.LOCATION.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d-J\d\d)',expand=False); d=d[d.card.isin(want)]; d['s']=(d.t-T0).dt.total_seconds(); A.append(d[['s','card','MSG_ID']])
A=pd.concat(A).sort_values('s'); A.to_parquet('/tmp/alcf/red/warn_cards.parquet'); g={k:x.values for k,x in A.groupby('card').s}; q=j[j.card.notna()]
def f(ref,x,y,sh=0): return np.array([(lambda e: False if e is None else np.searchsorted(e,s+sh-x,'left')>np.searchsorted(e,s+sh-y,'left'))(g.get(p)) for p,s in zip(q.card,ref)])
for h in (1,6,24,168): print('WARN on the failing card within',h,'h before the job START:',f(q.a,0,h*3600).mean().round(3),'other weeks',np.mean([f(q.a,0,h*3600,o).mean() for o in off if abs(o)>h*3600+86400] or [np.nan]).round(4))
b4=f(q.a,0,86400); inrun=np.array([(lambda e: False if e is None else np.searchsorted(e,s-900,'right')>np.searchsorted(e,max(a,s-86400),'left'))(g.get(p)) for p,s,a in zip(q.card,q.S,q.a)]); print('of',len(q),'jobs: suspect card before the start',b4.sum(),'| first sign only while running, at least 15 min before the loss',(inrun&~b4).sum(),'| neither',(~inrun&~b4).sum())
