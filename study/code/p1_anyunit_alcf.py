"""Addendum P-A on Mira or Theta: the choice of the paper repeated with a warning on ANY unit of the interrupted job counted as useful (chance level: units of the job / all units).
Rules: selection on the first 60% (as alcf.py). Rules and learned models: selection on 30-60% (as l2_eval.py). usage: p1_anyunit_alcf.py mira|theta"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
SYS=sys.argv[1]; D='/tmp/work/'; O=D+'anyunit/'; P=f'{D}learn/{SYS}_'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); say=lambda *x: print(*x,flush=True); G2=['saved','saved_low','saved_high','spent']
CK={'mira':jc.checkpoint_minutes(16,4,240,share=.3,nodes_per_link=128),'theta':jc.checkpoint_minutes(208,1,172,share=.3)}[SYS]
meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut,N=meta['t0'],meta['t1'],meta['cut'],int(meta['n_units']); c30=t0+.3*(t1-t0)
L=pd.read_parquet(f'{O}{SYS}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values,W.incident_gap); jobs=pd.read_parquet(f'{O}{SYS}_jobs.parquet'); A=pd.read_parquet(f'{O}{SYS}_alerts.parquet')
spend=lambda g: jc.actions(g[g.job>=0][['t','job','nodes']],CK,W)[1]; days=lambda a,b:(b-a)/DAY
def one(k,g,scope): return g[g.unit%4==0] if scope=='any unit' and SYS=='theta' and k.startswith('model') else g     # the models score slots of four nodes: one alert per slot for the chance level
def evaluate(seen,later,rate,start,tag,groups):
    first,last=L[(L.S>=start)&(L.S<cut)],L[(L.S>=cut)&(L.S<t1)]; worth=jc.break_even(first,jobs[(jobs.a>=start)&(jobs.a<cut)],CK,W); sp={k:spend(g) for k,g in seen.items()}; out=[]; T={}
    for scope in ('failing unit','any unit'):
        aj=None if scope=='failing unit' else {k:g[g.job>=0] for k,g in seen.items()}; T[scope]=t=jc.score({k:one(k,g,scope) for k,g in seen.items()},first,N,W,spent=sp,checkpoint=CK,typical=worth['benefit'],alert_jobs=aj)
        for (label,b),ks in groups.items():
            q=t.loc[ks]; pl=q.drop(columns=G2)
            for std,k in (('jobs',jc.choose(pl,family=1)[0]),('test 1',jc.choose(pl)[0]),('tests 1 and 2',jc.choose(q)[0])):
                r=dict(system=SYS,run=tag,scope=scope,group=label,budget=b,candidates=len(ks),standard=std,pick=k or 'none',sel_hits=0,sel_saved=0.,sel_spent=0.,later_inc=0,later_expected=0.,later_p=1.,later_saved=0.,later_spent=0.)
                if k:
                    g=later[k]; j=None if scope=='failing unit' else g[g.job>=0]; r.update(sel_hits=t.hits[k],sel_saved=t.saved[k],sel_spent=t.spent[k])
                    if len(g): e=jc.evidence(one(k,g,scope),last,N,W,j); s=pd.Series(jc.saved_work(g,last,W,checkpoint=CK,alert_jobs=j)).groupby([last.inc.values,last.job.values]).max().sum(); r.update(later_inc=e['hits'],later_expected=e['expected'],later_p=e['p'],later_saved=s,later_spent=spend(g))
                out.append(r)
    C=pd.DataFrame(out); say(f'--- {SYS} {tag}: selection incidents {first.inc.nunique()}, later {last.inc.nunique()}, break-even {worth["precision"]:.4f}'); say(C.assign(dep=C.pick!='none').groupby(['scope','standard'],sort=False)[['dep','later_inc','later_expected','later_saved','later_spent']].sum().round(1).to_string())
    m=T['any unit'][['hits','expected','p','saved','saved_low','spent']].join(T['failing unit'][['hits','expected','p','saved']],rsuffix='_unit'); big=m[m.saved>m.spent]; say('candidates',len(m),'| any-unit savings above the cost',len(big),'| lower limit above the cost',int((m.saved_low>m.spent).sum()),'| p < .05/K',int((m.p<.05/len(m)).sum())); say(m.sort_values('p').head(12).round(4).to_string()); return C,m
al={k:g for k,g in A.groupby('rule')}; seen={k:g[(g.t>=t0)&(g.t<cut)] for k,g in al.items()}; later={k:g[(g.t>=cut)&(g.t<t1)] for k,g in al.items()}; rate={k:jc.notifications(g.t.values,W)/days(t0,cut) for k,g in seen.items()}
seen={k:g for k,g in seen.items() if rate[k]<=max(B)}; C1,m1=evaluate(seen,later,rate,t0,'rules',{('rules',b):[k for k in seen if rate[k]<=b] for b in B}); m1.to_csv(f'{O}{SYS}_rules.csv'); say(C1[C1.standard!='x'].round(1).to_string(index=False))
z=np.load(P+'scores.npz'); m=np.load(P+'in.npz'); base,jn=float(m['base']),m['jn']; per=4 if SYS=='theta' else 1; D1=days(c30,cut)
def table(x): h,u,s,j=x.T; u=u.astype(int); a=pd.DataFrame(dict(t=np.repeat(base+h*3600,per),unit=(np.repeat(u,per)*per+np.tile(np.arange(per),len(u))),job=np.repeat(j.astype(int),per))); a['nodes']=jn[a.job.values]; return a
def threshold(x,b,d):
    h,s=x[:,0],x[:,2]; mx=pd.Series(s).groupby(h).max(); u=np.sort(mx.unique()); lo,hi=0,len(u); T=mx.index.values*3600.
    while lo<hi:
        c=(lo+hi)//2
        if jc.notifications(T[mx.values>=u[c]],W)<=b*d: hi=c
        else: lo=c+1
    return u[lo] if lo<len(u) else np.inf
s2={k:g[g.t>=c30] for k,g in seen.items()}; l2={k:later[k] for k in seen}; groups={}
for seed in (0,1,2):
    for nm in ('job','hw','both'):
        cv,f0,f1=[z[f'top|{nm}|{seed}|{k}'] for k in ('cv|0','fin|0','fin|1')]
        for b in B: k=f'model {nm}|{seed}|{b}'; a,c=threshold(cv,b,D1),threshold(f0,b,D1); s2[k]=jc.thin(table(cv[cv[:,2]>=a]),W); l2[k]=jc.thin(table(f1[f1[:,2]>=c]),W)
    for b in B: groups[(f'seed {seed}',b)]=[f'model {nm}|{seed}|{b}' for nm in ('job','hw','both')]+[k for k in seen if rate[k]<=b]
C2,m2=evaluate(s2,l2,rate,c30,'rules and models',groups); m2.to_csv(f'{O}{SYS}_models.csv'); pd.concat([C1,C2]).to_csv(f'{O}{SYS}_choice.csv',index=False); say(m2[m2.index.str.startswith('model')].round(3).to_string())
