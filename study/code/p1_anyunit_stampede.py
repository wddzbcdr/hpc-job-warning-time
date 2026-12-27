"""Addendum P-A on Stampede: the choice of addendum M repeated with a warning on any sampled host of the interrupted job counted as useful.
usage: p1_anyunit_stampede.py"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
P='/tmp/work/fresco/'; O='/tmp/work/anyunit/'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); CK=jc.checkpoint_minutes(32,1,150,share=.3); say=lambda *x: print(*x,flush=True); G2=['saved','saved_low','saved_high','spent']
d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','nh']).rename(columns={'jid':'job','nh':'nodes'}); d['nodes']=d.nodes.fillna(1).clip(lower=1); held=d.drop_duplicates(['job','host']).groupby('job').size(); J=d.drop_duplicates('job').sort_values('job').reset_index(drop=True); del d
slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(slots.index.min()*600),float(slots.index.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0); units=int(slots[(slots.index*600>=c30)&(slots.index*600<cut)].median()); units2=int(slots[slots.index*600>=cut].median())
L=pd.read_parquet(P+'k_losses.parquet'); L['units']=held.reindex(L.job).values; first,last=L[(L.S>=c30)&(L.S<cut)],L[L.S>=cut]; say('sampled hosts per lost job',L.drop_duplicates('job').units.quantile([.1,.5,.9,.99]).tolist(),'nodes',L.drop_duplicates('job').nodes.quantile([.1,.5,.9,.99]).tolist(),'multi-node jobs',round((L.drop_duplicates('job').nodes>1).mean(),3))
z=pd.read_pickle(P+'m2_alerts.pkl'); cand,later=z['cand'],z['later']; nodes=J.nodes.values; jb=J.job.values; spend=lambda v: jc.actions(pd.DataFrame(dict(t=v.t.values,job=v.job.values,nodes=nodes[np.searchsorted(jb,v.job.values)])),CK,W)[1] if len(v) else 0.
worth=jc.break_even(first.drop_duplicates('job'),J[(J.a>=c30)&(J.a<cut)],CK,W); sp={k:spend(a) for k,a in cand.items()}; out=[]; T={}
def outcome(v,scope):
    if not len(v): return dict(later_inc=0,later_expected=0.,later_p=1.,later_saved=0.,later_spent=0.)
    j=None if scope=='failing unit' else v; e=jc.evidence(v,last,units2,W,j); s=pd.Series(jc.saved_work(v,last,W,checkpoint=CK,alert_jobs=j)).groupby([last.inc.values,last.job.values]).max(); return dict(later_inc=e['hits'],later_expected=e['expected'],later_p=e['p'],later_saved=s.sum(),later_spent=spend(v),later_top=s.max())
for scope in ('failing unit','any unit'):
    T[scope]=t=jc.score(cand,first,units,W,spent=sp,checkpoint=CK,typical=worth['benefit'],alert_jobs=None if scope=='failing unit' else cand); say(scope); X=t.join(pd.DataFrame({k:outcome(later[k],scope) for k in cand}).T); X.to_csv(f"{O}stampede_{scope.replace(' ','_')}.csv"); say(X.drop(columns=['saved_high']).round(4).to_string())
    for s in (0,1,2):
        for b in B:
            ks=[f'{s}|{b}|{m}' for m in ('usage','job','both')]; q=t.loc[ks]; pl=q.drop(columns=G2)
            for std,k in (('jobs',jc.choose(pl,family=1)[0]),('test 1',jc.choose(pl)[0]),('tests 1 and 2',jc.choose(q)[0])): out.append(dict(system='stampede',scope=scope,seed=s,budget=b,standard=std,pick=k or 'none',**({c:X.loc[k,c] for c in ('hits','expected','p','saved','saved_low','spent','later_inc','later_expected','later_p','later_saved','later_spent')} if k else {})))
C=pd.DataFrame(out); C.to_csv(O+'stampede_choice.csv',index=False); say(C.assign(dep=C.pick!='none').groupby(['scope','standard'],sort=False)[['dep','later_inc','later_expected','later_saved','later_spent']].sum().round(1).to_string()); say(C[C.pick!='none'].round(3).to_string(index=False)); say('incidents later',last.inc.nunique(),'units',units,units2)
