"""Addendum S, follow-up: how often does an operator who compares point estimates deploy a rule when the warnings carry no information, and what does it bring later?
All warnings of the selection period are moved by one random time, those of the later period by another one. usage: u3_net_null.py mira|theta [shifts]"""
import sys, json, time, contextlib, io, numpy as np, pandas as pd
from numba import njit
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SYS=sys.argv[1]; SHIFTS=int(sys.argv[2]) if len(sys.argv)>2 else 300; NAME={'mira':'0004012E c=1','theta':'CORRECTABLE_MEMORY 18952 c=1'}[SYS]
src=open('/mnt/project-files/paper2/code/q2_controls.py').read(); pre=src[:src.index("    ev=pd.read_parquet(f'{D}x2_{SYS}_events.parquet')")].replace('REPS=int(sys.argv[2]) if len(sys.argv)>2 else 200','REPS=0').replace("SHIFTS=int(sys.argv[3]) if len(sys.argv)>3 else 1000",f"SHIFTS={SHIFTS}"); exec(compile(pre,'q2','exec'))
NET=lambda t: (t.saved-t.spent).idxmax() if (t.saved>t.spent).any() else None
last=L[(L.S>=cut)&(L.S<t1)].reset_index(drop=True); late={k:g[(g.t>=cut)&(g.t<t1)] for k,g in A.groupby('rule')}; SEED=int(sys.argv[3]) if len(sys.argv)>3 else 5; rng=np.random.default_rng(SEED); rows=[]; own=[]; tt=time.time()
def billof(g,l): y=lookup(g); _,c,v=jc.bill(y[y.nodes>0],l,CK,H,W); return v.sum(),c      # a few job records have no nodes
for i in range(SHIFTS):
    s1,s2=rng.uniform(3*DAY,(cut-t0)-3*DAY),rng.uniform(3*DAY,(t1-cut)-3*DAY); mv=lambda g,a,b,s: g.assign(t=a+(g.t-a+s)%(b-a)); T=pd.DataFrame({k:billof(mv(g,t0,cut,s1),first) for k,g in al.items()},index=['saved','spent']).T; own.append((T.saved[NAME],T.spent[NAME])+billof(mv(late[NAME],cut,t1,s2),last))
    for b in B:
        k=NET(T.loc[[k for k in al if rate[k]<=b]]); r=dict(shift=i,budget=b,pick=k or 'none',sel_saved=0. if k is None else T.saved[k],sel_spent=0. if k is None else T.spent[k],saved=0.,spent=0.)
        if k: r['saved'],r['spent']=billof(mv(late[k],cut,t1,s2),last)
        rows.append(r)
    if i%25==24: print(SYS,i+1,round(time.time()-tt),'s',flush=True)
R=pd.DataFrame(rows); R.to_csv(f'/tmp/work/new/netop/u3_{SYS}_null_{SEED}.csv',index=False); own=pd.DataFrame(own,columns=['sel_saved','sel_spent','saved','spent']); own.to_csv(f'/tmp/work/new/netop/u3_{SYS}_own_{SEED}.csv',index=False)
R['dep']=R.pick!='none'; R['gain']=R.saved-R.spent; print(R.groupby('budget').agg(deployed=('dep','mean'),sel_saved=('sel_saved','mean'),sel_spent=('sel_spent','mean'),saved=('saved','mean'),spent=('spent','mean'),gain=('gain','mean'),win=('gain',lambda v:(v>0).mean())).round(3).to_string())
print('the rule itself, moved in time:',own.describe(percentiles=[.5,.9,.95,.99]).round(0).to_string()); 
