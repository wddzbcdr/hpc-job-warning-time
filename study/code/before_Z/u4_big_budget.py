"""Addendum S, question 2: budgets of 10, 20 and 50 notifications per day on Mira and Theta (rules). usage: u4_big_budget.py mira|theta"""
import sys, json, time, contextlib, io, numpy as np, pandas as pd
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SYS=sys.argv[1]; BB=(5,10,20,50); T1=time.time()
# all rules with at most 50 notifications per day in the selection period (first lines of x2_export_alcf.py, other limit)
src=open('/mnt/project-files/paper2/code/x2_export_alcf.py').read(); a=src.index('with contextlib'); b=src.index('# the job on the hardware'); ns=dict(sys=sys,np=np,pd=pd,contextlib=contextlib,io=io,SYS=SYS); exec(compile(src[a:b].replace('<=5]','<=50]'),'x2','exec'),ns); ALL=ns['A'].copy(); print(SYS,'rules up to 50 per day',ALL.rule.nunique(),'alerts',len(ALL),round(time.time()-T1),'s',flush=True)
pre=open('/mnt/project-files/paper2/code/q2_controls.py').read(); pre=pre[:pre.index("    x=al[max(al,key=lambda k:len(al[k]))]")].replace('REPS=int(sys.argv[2]) if len(sys.argv)>2 else 200','REPS=0'); old=sys.argv; sys.argv=['x',SYS]; exec(compile(pre,'q2','exec')); sys.argv=old
g0=ALL[(ALL.t>=t0)&(ALL.t<t1)].reset_index(drop=True); U_=g0[['t','unit']].drop_duplicates().reset_index(drop=True); y=lookup(U_); U_['job']=-1; U_['nodes']=0.; U_.loc[y.index,'job']=y.job.values; U_.loc[y.index,'nodes']=y.nodes.values; g0=g0.merge(U_,on=['t','unit'],how='left'); print('alerts with a job',round((g0.job>=0).mean(),3),round(time.time()-T1),'s',flush=True)
old_=pd.read_parquet(f'/tmp/work/tables/{SYS}_alerts.parquet'); k=old_.rule.unique()[0]; q1,q2=old_[(old_.rule==k)&(old_.t>=t0)&(old_.t<t1)],g0[g0.rule==k]; print('same alerts and jobs as before for',k,len(q1),len(q2),np.array_equal(np.sort(q1.job.values),np.sort(q2.job.values)))
last=L[(L.S>=cut)&(L.S<t1)].reset_index(drop=True); on=lambda g: g.loc[(g.job>=0)&(g.nodes>0),['t','job','nodes']]; seen={k:g[g.t<cut] for k,g in g0.groupby('rule')}; later={k:g[g.t>=cut] for k,g in g0.groupby('rule')}; rate={k:jc.notifications(g.t.values,W)/((cut-t0)/DAY) for k,g in seen.items()}; seen={k:g for k,g in seen.items() if len(g) and rate[k]<=50}
ev=pd.read_parquet(f'/tmp/work/tables/{SYS}_events.parquet').rename(columns={'t':'S'}).assign(a=np.nan); evf=ev[(ev.S>=t0)&(ev.S<cut)]; E={}
for k,g in seen.items(): h,p=jc.caught(g,evf,N,W,need_job=False); E[k]=dict(hits=int(h.sum()),p=jc.core.poisson.sf(h.sum()-1,p.sum()) if h.any() else 1.)
E=pd.DataFrame(E).T; T=jc.score(seen,first,N,W,checkpoint=CK,alert_jobs={k:on(g) for k,g in seen.items()},interval=H); print('scored',len(T),round(time.time()-T1),'s',flush=True); rows=[]; TESTS=['saved','saved_low','saved_high','spent']
for b in BB:
    fit=[k for k in seen if rate[k]<=b]; e=E.loc[fit]; e=e[e.p<.05].sort_values('hits',ascending=False); t=T.loc[fit]; net=(t.saved-t.spent)
    for s,k in {'events':e.index[0] if len(e) else None,'jobs':jc.choose(t.drop(columns=TESTS),family=1)[0],'test 1':jc.choose(t.drop(columns=TESTS))[0],'tests 1 and 2':jc.choose(t)[0],'net':net.idxmax() if (net>0).any() else None}.items():
        r=dict(system=SYS,budget=b,candidates=len(fit),standard=s,pick=k or 'none',hits=0 if k is None else int(t.hits[k]),p=1. if k is None else t.p[k],later=0,expected=0.,saved=0.,spent=0.)
        if k: x=jc.evidence(later[k],last,N,W,on(later[k])); _,c,v=jc.bill(on(later[k]),last,CK,H,W); r.update(later=x['hits'],expected=x['expected'],saved=v.sum(),spent=c)
        rows.append(r)
R_=pd.DataFrame(rows); R_.to_csv(f'/tmp/work/new/netop/u4_{SYS}_big.csv',index=False); T.assign(rate=pd.Series(rate)).to_csv(f'/tmp/work/new/netop/u4_{SYS}_rules.csv'); print(R_.round(3).to_string(index=False)); print('seconds',round(time.time()-T1))
