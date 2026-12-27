"""Mira, secondary: when before the loss do warnings on the same hardware appear, and at which level (compute card, node board, midplane)? Control: the same place at the same clock time 7, 14, 21 and 28 days earlier and later."""
import numpy as np, pandas as pd, glob
T0=pd.Timestamp('2013-01-01'); j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); L=j.LOCATION_x if 'LOCATION_x' in j else j.LOCATION; j['S']=(j.t-T0).dt.total_seconds()
j['card']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d-J\d\d)',expand=False); j['board']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False); j['mid']=L.str.extract(r'^(R[0-9A-Z]{2}-M[01])',expand=False); print('with card',j.card.notna().sum(),'board',j.board.notna().sum(),'midplane',j.mid.notna().sum())
want={k:set(j[k].dropna()) for k in ('card','board','mid')}; A=[]
for f in sorted(glob.glob('/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet')):
    if f.endswith('_msg.parquet'): continue
    d=pd.read_parquet(f,columns=['SEVERITY','t','LOCATION','MSG_ID'],filters=[('SEVERITY','==','WARN')]); x=d.LOCATION.str.extract(r'^((R[0-9A-Z]{2}-M[01])(-N\d\d)?(-J\d\d)?)'); d['mid']=x[1]; d['board']=(x[1]+x[2]).where(x[2].notna()); d['card']=(x[1]+x[2]+x[3]).where(x[3].notna()); d=d[d.mid.isin(want['mid'])]; d['s']=(d.t-T0).dt.total_seconds(); A.append(d[['s','mid','board','card']])
A=pd.concat(A).sort_values('s'); print('WARN events on the midplanes concerned',len(A))
W=[(0,1),(1,5),(5,15),(15,90),(90,360),(360,1440)]; off=[d*86400*7*s for d in (1,2,3,4) for s in (-1,1)]
for lev in ('card','board','mid'):
    g={k:x.values for k,x in A[A[lev].notna()].groupby(lev,observed=True).s}; q=j[j[lev].notna()]; r=[]
    for a,b in W:
        def f(sh): 
            v=[]
            for p,s in zip(q[lev],q.S+sh): 
                e=g.get(p); v.append(False if e is None else np.searchsorted(e,s-a*60-(0 if a else 1e-3),'right')>np.searchsorted(e,s-b*60,'left'))
            return np.array(v)
        h=f(0); c=np.mean([f(o) for o in off],0); r.append((f'{a}-{b} min',len(q),round(h.mean(),3),round(c.mean(),3),round((h-c).mean(),3)))
    print(lev); print(pd.DataFrame(r,columns=['before the loss','jobs','share with a WARN','same place, other weeks','difference']).to_string(index=False))
