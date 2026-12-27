"""Addendum P-A on Marconi100: the choice of the paper repeated with a warning on any node of the job counted as useful. Same blocks, budgets, models and history as examples/m100.py.
usage: p1_anyunit_m100.py TAG..."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
D='/tmp/work/'; O=D+'anyunit/'; BUD=(.1,.25,.5,1,2,5); FOLDS=range(153,159); W=jc.Window(); CK=jc.checkpoint_minutes(320,2,np.inf,share=.3); G2=['saved','saved_low','saved_high','spent']; say=lambda *x: print(*x,flush=True)
rows=pd.read_parquet(D+'x3_job_rows.parquet'); held=rows.groupby('job').unit.nunique(); key=rows.drop_duplicates(['unit','a']).set_index(['unit','a']).job; blocks=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); U=int(round(blocks.units.mean())); NODES=rows.unit.nunique()
jobs=pd.read_parquet(D+'x3_jobs_all.parquet'); jl=pd.read_parquet(D+'x1_job_losses.parquet'); jl['row']=jl.job; jl['job']=key.reindex(pd.MultiIndex.from_frame(jl[['unit','a']])).values; bl=pd.read_parquet(D+'x1_busy_losses.parquet'); say('job losses matched to a job row',round(jl.job.notna().mean(),3),'busy',round((bl.job>=0).mean(),3),'nodes in rows',NODES,'scorable nodes',U)
def prep(d): d=d[d.a.notna()].copy(); d['job']=d.job.fillna(-1); miss=d.job<0; d.loc[miss,'job']=-2-np.arange(miss.sum()); d['job']=d.job.astype(int); d['units']=held.reindex(d.job).fillna(1).values*U/NODES; d['inc']=jc.incidents(d.S.values,W.incident_gap); return d     # units: the share of the job's nodes that is scorable on average
jl,bl=prep(jl),prep(bl); say('nodes per interrupted job',jl.drop_duplicates('job').nodes.quantile([.1,.5,.9,.99]).tolist(),'units per lost job',bl.drop_duplicates(['job']).units.quantile([.1,.5,.9,.99]).round(1).tolist()); out=[]
for TAG in sys.argv[1:]:
    A=pd.read_parquet(f'{D}x1_alerts_{TAG}.parquet'); at=pd.read_parquet(f'{D}x3_jobs_{TAG}.parquet'); tab=lambda g: at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]
    for f in FOLDS:
        typ=jc.break_even(jl[jl.S<blocks.start[f]].drop_duplicates('row'),jobs[jobs.a<blocks.start[f]],CK,W)['benefit']; seen=list(range(152,f)); now_j=jl[(jl.block==f)&(jl.m>0)]
        for b in BUD:
            a=A[A.budget==b]; c={}
            for m in 'ABC':
                x=a[a['set']==m]; first=[x[(x.fold==153)&(x.part=='v')]] if f>153 else []; c[m]=pd.concat(first+[x[(x.fold==q)&(x.part=='t')] for q in range(153,f-1)]+[x[(x.fold==f)&(x.part=='v')]])
            J_={m:tab(g) for m,g in c.items()}; sp={m:jc.actions(J_[m],CK,W)[1] for m in c}
            for scope in ('failing unit','any unit'):
                aj=None if scope=='failing unit' else J_
                for pop,d in (('interrupted jobs',jl),('busy nodes',bl)):
                    t=jc.score(c,d[(d.m>0)&d.block.isin(seen)],U,W,spent=sp,checkpoint=CK,typical=typ,alert_jobs=aj); pl=t.drop(columns=G2)
                    for std,k in (('jobs',jc.choose(pl,family=1)[0]),('test 1',jc.choose(pl)[0]),('tests 1 and 2',jc.choose(t)[0])):
                        r=dict(tag=TAG,fold=f,budget=b,scope=scope,losses=pop,standard=std,pick=k or 'none',later_inc=0,later_expected=0.)
                        if k: g=A[(A['set']==k)&(A.budget==b)&(A.fold==f)&(A.part=='t')]; e=jc.evidence(g,now_j,U,W,None if scope=='failing unit' else tab(g)) if len(g) else dict(hits=0,expected=0.); r.update(hits=t.hits[k],p=t.p[k],saved=t.saved[k],saved_low=t.saved_low[k],spent=t.spent[k],later_inc=e['hits'],later_expected=e['expected'])
                        out.append(r)
                    if b in (1,5) and f==158: say(TAG,f,b,scope,pop,'\n',t[['hits','expected','p','saved','saved_low','spent']].round(3).to_string())
C=pd.DataFrame(out); C.to_csv(O+'m100_choice.csv',index=False); say(C.assign(dep=C.pick!='none').groupby(['losses','scope','standard','tag'],sort=False)[['dep','later_inc','later_expected']].sum().round(2).unstack().to_string())
