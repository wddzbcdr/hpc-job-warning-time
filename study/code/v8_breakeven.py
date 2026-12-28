"""Break-even precision of a warning 15 minutes ahead, without periodic checkpoints and on top of the best single interval; first 60% (Marconi100: blocks 152-157, i.e. what fold 158 sees)."""
import json, numpy as np, pandas as pd, sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from settings import *; import jobclock as jc
T=TABLES; W=jc.Window(); out=[]
CK=lambda s,f: cost(s.split()[0],f,(s.split()+[None])[1])
H={f:{s:hours(s.split()[0],f,(s.split()+[None])[1],158 if s[0]=='m' and 'marconi' in s else None) for s in ('marconi100 partner','marconi100 shared','marconi100 local','stampede','mira','theta','intrepid')} for f in (.3,.1,1.)}
for f in (.3,.1,1.):
    for s,h in H[f].items():
        b0=s.split()[0]
        if b0=='marconi100':
            b=pd.read_parquet(T+'marconi100_blocks.parquet').set_index('block'); L=read('marconi100_losses').drop_duplicates('job'); J=pd.read_parquet(T+'marconi100_jobs.parquet'); cut=b.start[158]; L=L[L.S<cut]; J=J[J.a<cut]
        elif b0=='stampede':
            m=json.load(open(T+'stampede_meta.json')); L=pd.read_parquet(T+'stampede_lost_jobs.parquet'); J=pd.read_parquet(T+'stampede_jobs.parquet'); L=L[(L.S>=m['start'])&(L.S<m['cut'])]; J=J[(J.a>=m['start'])&(J.a<m['cut'])]
        else:
            m=json.load(open(T+s+'_meta.json')); L=pd.read_parquet(T+s+'_losses.parquet'); J=pd.read_parquet(T+s+'_jobs.parquet'); L=L[(L.S>=m['t0'])&(L.S<m['cut'])]; J=J[J.a<m['cut']]
        p=jc.break_even(L,J,CK(s,f),W); q=jc.break_even(L,J,CK(s,f),W,safe_every=60.*h); out.append(dict(share=f,system=s,hours=h,without=100*p['precision'],with_schedule=100*q['precision'],benefit=p['benefit'],benefit_s=q['benefit'],jobs=len(L)))
O=pd.DataFrame(out); O.to_csv(OUT+'value/v8_breakeven.csv',index=False); print(O.round(2).to_string(index=False))
