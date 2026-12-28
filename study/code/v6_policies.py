"""Table of policies with the same accounting as the tests: a checkpoint counts only if it was finished before the loss.
Node-hours lost to node failures and spent on checkpoints, in percent of the node-hours used, last 40% of the period (Marconi100, Stampede, Mira, Theta, Intrepid).
usage: v6_policies.py [share of memory written] [how Marconi100 stores checkpoints: partner|shared|local]"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from settings import *; import jobclock as jc
SH=float(sys.argv[1]) if len(sys.argv)>1 else .3; FS=sys.argv[2] if len(sys.argv)>2 else 'partner'; T=TABLES; LEAD=15.; out=[]; HOURS=(1,1.5,2,3,4,6,8,12,16,24,36,48,np.inf)
CK=dict(Marconi100=cost('m100',SH,FS),Stampede=cost('stampede',SH),Mira=cost('mira',SH),Theta=cost('theta',SH),Intrepid=cost('intrepid',SH)); FIX={s:hours(s if s!='Marconi100' else 'm100',SH,FS if s=='Marconi100' else None) for s in CK}
for s,ck in CK.items():
    k=s.lower(); J=pd.read_parquet(T+k+'_jobs.parquet'); J=J[(J.e>J.a)&(J.nodes>0)]
    if s=='Marconi100': L=read('marconi100_losses').sort_values('S').drop_duplicates('job'); lo,hi=J.a.min(),J.e.max(); cut=lo+.6*(hi-lo)
    else: L=pd.read_parquet(T+(k+'_lost_jobs' if s=='Stampede' else k+'_losses')+'.parquet').sort_values('S').drop_duplicates('job'); cut=json.load(open(T+k+'_meta.json'))['cut']
    since=data(k)[2]                                                        # losses are recorded from here on (Intrepid: ten months after the first job)
    L=L[L.S>L.a]; j0,l0,j1,l1=J[(J.a>=since)&(J.a<cut)],L[(L.S>=since)&(L.S<cut)],J[J.a>=cut],L[L.S>=cut]; best=jc.best_interval(j0,l0,ck,HOURS)/60; H=FIX.get(s,best); used,_,none=jc.schedule_cost(j1,l1,ck); n=l1.nodes.values.astype(float); r=(l1.S-l1.a).values/60; c=np.asarray(ck(n),float); m=j1.nodes.values.astype(float); w=m*(j1.e-j1.a).values; meanc=(np.asarray(ck(m),float)/60*m*w).sum()/w.sum(); inc=jc.incidents(l1.S.values)
    row=lambda p,spent,lost: out.append(dict(system=s,policy=p,hours=H,spent=100*spent/used,lost=100*lost/used,total=100*(spent+lost)/used))
    row('no checkpoint',0,none); 
    for p,h in (('every hour',1),('best single interval',H)): _,sp,lo_=jc.schedule_cost(j1,l1,ck,h*60); row(p,sp,lo_)
    ok=(r>LEAD)&(c<=LEAD); saves=n*np.where(ok,r-LEAD,0)/60; each=n*c/60; kept=np.floor(np.maximum(r-c,0)/(H*60))*H*60 if np.isfinite(H) else 0*r; over=n*np.where(ok,np.maximum(r-LEAD-kept,0),0)/60; _,sp,lo_=jc.schedule_cost(j1,l1,ck,H*60)
    row('perfect warnings',each[ok].sum(),none-saves.sum())
    for rec,pr in ((.4,.5),(.4,.05),(.1,.5)): row(f'warnings {rec} {pr}',rec*each[ok].sum()+rec*len(l1)*(1/pr-1)*meanc,none-rec*saves.sum())
    row('best interval + perfect warnings',sp+each[ok].sum(),lo_-over.sum())
    for rec,pr in ((.4,.5),(.4,.05),(.1,.5)): row(f'best interval + warnings {rec} {pr}',sp+rec*each[ok].sum()+rec*len(l1)*(1/pr-1)*meanc,lo_-rec*over.sum())
    print(s,'best on the first 60%:',best,'h, used',H,'| later lost jobs',len(l1),'incidents',len(np.unique(inc)),'| interruptions per million node-hours, all data',round(1e6*len(L)/((J.e-J.a)*J.nodes/3600).sum(),2),flush=True)
O=pd.DataFrame(out); O.to_csv(OUT+f'value/v6_policies_{SH:g}_{FS}.csv',index=False); print(O.pivot(index='policy',columns='system',values='total').reindex(O.policy.unique())[list(CK)].round(3).to_string())
