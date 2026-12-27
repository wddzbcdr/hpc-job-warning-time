"""Addendum S, question 1: an operator who compares point estimates (saved minus spent) instead of a confidence limit.
Reads the candidate tables of the final run and scores the choices on later data. usage: u1_net.py"""
import sys, json, numpy as np, pandas as pd
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
D='/tmp/work/tables/'; F='/mnt/project-files/paper2/results/final3/'; W=jc.Window(); B=(0.1,0.25,0.5,1,2,5); DAY=86400.; out=[]
def choose(t,gate1):
    t=t[t.saved>t.spent]
    if gate1 is not None: t=t[(t.hits>0)&(t.p<0.05/gate1)]
    return (t.saved-t.spent).idxmax() if len(t) else None
# Mira, Theta: rules
for s,H,C in ((x,hours(x),cost(x)) for x in ('mira','theta')):
    m=json.load(open(D+f'{s}_meta.json')); T=pd.read_csv(F+f'{s}_rules.csv',index_col=0); L=pd.read_parquet(D+f'{s}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values,30); L=L[(L.S>=m['cut'])&(L.S<m['t1'])]
    A=pd.read_parquet(D+f'{s}_alerts.parquet'); rate=T.notifications/((m['cut']-m['t0'])/DAY)
    for b in B:
        t=T[rate<=b]
        for n,g1 in (('net',None),('test 1 and net',len(t))):
            k=choose(t,g1); r=dict(system=s,seed=0,fold=0,budget=b,standard=n,pick=k or 'none',sel_saved=0. if k is None else t.saved[k],sel_spent=0. if k is None else t.spent[k],sel_hits=0 if k is None else t.hits[k],later=0,expected=0.,saved=0.,spent=0.)
            if k:
                g=A[(A.rule==k)&(A.t>=m['cut'])&(A.t<m['t1'])]; aj=g.loc[g.job>=0,['t','job','nodes']]; e=jc.evidence(g,L,int(m['n_units']),W,aj); _,sp,v=jc.bill(aj,L,C,H*60.,W); r.update(later=e['hits'],expected=e['expected'],saved=v.sum(),spent=sp)
            out.append(r)
# Marconi100
rd=lambda n: pd.read_parquet(D+f'marconi100_{n}.parquet'); bl=rd('blocks').set_index('block'); U=int(round(bl.units.mean())); C=cost('m100'); HB={f:60.*hours('m100',block=f) for f in range(153,159)}
job,busy=rd('job_losses'),rd('busy_losses')
for d in (job,busy): d['inc']=jc.incidents(d.S.values,30)
job,busy=job[job.m>0],busy[busy.m>0]
for sd in range(3):
    T=pd.read_csv(F+f'm100_scores_seed{sd}_partner_lost_node.csv'); A,at=rd(f'alerts_seed{sd}'),rd(f'alert_jobs_seed{sd}')
    for (f,b),t in T.groupby(['fold','budget']):
        t=t.set_index('name')
        for n,g1 in (('net',None),('test 1 and net',len(t))):
            k=choose(t,g1); r=dict(system='m100',seed=sd,fold=f,budget=b,standard=n,pick=k or 'none',sel_saved=0. if k is None else t.saved[k],sel_spent=0. if k is None else t.spent[k],sel_hits=0 if k is None else t.hits[k],later=0,expected=0.,saved=0.,spent=0.)
            if k:
                g=A[(A['set']==k)&(A.budget==b)&(A.fold==f)&(A.part=='t')]; aj=at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]
                e=jc.evidence(g,busy[busy.block==f],U,W,aj); _,sp,v=jc.bill(aj,busy[busy.block==f],C,HB[f],W); r.update(later=e['hits'],expected=e['expected'],saved=v.sum(),spent=sp)
            out.append(r)
# Stampede
m=json.load(open(D+'stampede_meta.json')); A=pd.read_parquet(D+'stampede_alerts.parquet'); L=pd.read_parquet(D+'stampede_losses.parquet'); X=pd.read_parquet(D+'stampede_lost_jobs.parquet'); C=cost('stampede'); HS=60.*hours('stampede'); T=pd.read_csv(F+'stampede_scores.csv')
for d in (L,X): d['inc']=jc.incidents(d.S.values,30)
L,X=(d[(d.S>=m['cut'])&(d.S<m['t1'])] for d in (L,X))
for (sd,b),t in T.groupby(['seed','budget']):
    t=t.set_index('name')
    for n,g1 in (('net',None),('test 1 and net',len(t))):
        k=choose(t,g1); r=dict(system='stampede',seed=sd,fold=0,budget=b,standard=n,pick=k or 'none',sel_saved=0. if k is None else t.saved[k],sel_spent=0. if k is None else t.spent[k],sel_hits=0 if k is None else t.hits[k],later=0,expected=0.,saved=0.,spent=0.)
        if k:
            g=A[(A.part=='later')&(A.seed==sd)&(A.budget==b)&(A.model==k)]; aj=g[['t','job','nodes']]; e=jc.evidence(g,L,m['n_units_later'],W,aj); _,sp,v=jc.bill(aj,X,C,HS,W); r.update(later=e['hits'],expected=e['expected'],saved=v.sum(),spent=sp)
        out.append(r)
R=pd.DataFrame(out); R.to_csv('/tmp/work/new/netop/u1_net.csv',index=False)
G=R.assign(dep=R.pick!='none').groupby(['system','standard','seed'],sort=False).agg(choices=('dep','size'),dep=('dep','sum'),later=('later','sum'),expected=('expected','sum'),saved=('saved','sum'),spent=('spent','sum'),sel_saved=('sel_saved','sum'),sel_spent=('sel_spent','sum')).round(1); print(G.to_string())
print(R[(R.pick!='none')&(R.system!='m100')].round(1).to_string(index=False))
