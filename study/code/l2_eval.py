"""Addendum I, evaluation: learned models next to the rules on Mira or Theta, chosen on 30-60% of the period and scored once on the last 40%.
usage: l2_eval.py mira|theta"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SYS=sys.argv[1]; D='/tmp/work/'; P=f'{D}learn/{SYS}_'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); say=lambda *x: print(*x,flush=True)
CK={'mira':jc.checkpoint_minutes(16,4,240,share=.3,nodes_per_link=128),'theta':jc.checkpoint_minutes(208,1,172,share=.3)}[SYS]
meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut,units=meta['t0'],meta['t1'],meta['cut'],int(meta['n_units']); c30=t0+.3*(t1-t0); D0,D1,D2=(cut-t0)/DAY,(cut-c30)/DAY,(t1-cut)/DAY
L=pd.read_parquet(f'{D}x2_{SYS}_losses.parquet').sort_values('S').drop_duplicates(['a','E','nodes'],ignore_index=True); L['inc']=jc.incidents(L.S.values,W.incident_gap); first,last=L[(L.S>=c30)&(L.S<cut)],L[(L.S>=cut)&(L.S<t1)]
ev=pd.read_parquet(f'{D}x2_{SYS}_events.parquet').rename(columns={'t':'S'}).assign(a=np.nan); ev1=ev[(ev.S>=c30)&(ev.S<cut)]; jobs=pd.read_parquet(f'{D}x2_{SYS}_jobs.parquet'); worth=jc.break_even(first,jobs[(jobs.a>=c30)&(jobs.a<cut)],CK,W)
z=np.load(P+'scores.npz'); m=np.load(P+'in.npz'); base,jn=float(m['base']),m['jn']; HB=z['bins']; pos=pd.read_parquet(P+'pos.parquet'); per=4 if SYS=='theta' else 1
say(SYS,'incidents in 30-60%',first.inc.nunique(),'later',last.inc.nunique(),'break-even',round(worth['precision'],4))
def table(x): h,u,s,j=x.T; u=u.astype(int); a=pd.DataFrame(dict(t=np.repeat(base+h*3600,per),unit=(np.repeat(u,per)*per+np.tile(np.arange(per),len(u))),job=np.repeat(j.astype(int),per))); a['nodes']=jn[a.job.values]; return a
def threshold(x,b,days):
    '''lowest score within the budget; the rate counts hours with at least one unit above it'''
    h,s=x[:,0],x[:,2]; mx=pd.Series(s).groupby(h).max(); u=np.sort(mx.unique()); lo,hi=0,len(u); T=mx.index.values*3600.
    while lo<hi:
        c=(lo+hi)//2
        if jc.notifications(T[mx.values>=u[c]],W)<=b*days: hi=c
        else: lo=c+1
    return u[lo] if lo<len(u) else np.inf
def cutoff(x,thr): c=np.floor((x[:,0]-np.ceil((c30-base)/3600))/360); low=pd.Series(x[:,2]).groupby(c).agg(['min','size']); return int(((low['min']>=thr)&(low['size']>=4000)).sum())     # blocks whose stored rows end above the threshold
rules={k:g for k,g in pd.read_parquet(f'{D}x2_{SYS}_alerts.parquet').groupby('rule')}; rate={k:jc.notifications(g.t[(g.t>=t0)&(g.t<cut)].values,W)/D0 for k,g in rules.items()}; seen={k:g[(g.t>=c30)&(g.t<cut)] for k,g in rules.items() if rate[k]<=max(B)}; later={k:rules[k][(rules[k].t>=cut)&(rules[k].t<t1)] for k in seen}; R=[]
for seed in (0,1,2):
    for nm in ('job','hw','both'):
        cv,f0,f1=[z[f'top|{nm}|{seed}|{k}'] for k in ('cv|0','fin|0','fin|1')]
        for b in B:
            k=f'model {nm}|{seed}|{b}'; a,c=threshold(cv,b,D1),threshold(f0,b,D1); seen[k]=jc.thin(table(cv[cv[:,2]>=a]),W); later[k]=jc.thin(table(f1[f1[:,2]>=c]),W); R.append((k,jc.notifications(seen[k].t.values,W)/D1,jc.notifications(later[k].t.values,W)/D2,cutoff(cv,a),cutoff(f1,c)))
R=pd.DataFrame(R,columns=['key','rate','later_rate','cut_short','later_cut_short']).set_index('key'); say('blocks with stored rows cut short',R.cut_short.sum(),R.later_cut_short.sum())
spend=lambda g: jc.actions(g[g.job>=0][['t','job','nodes']],CK,W)[1]; sp={k:spend(g) for k,g in seen.items()}; T=jc.score(seen,first,units,W,spent=sp,checkpoint=CK,typical=worth['benefit']); G2=['saved','saved_low','saved_high','spent']
def outcome(g):
    e=jc.evidence(g,last,units,W) if len(g) else dict(hits=0,expected=0.,p=1.); s=jc.saved_work(g,last,W,checkpoint=CK).sum() if len(g) else 0.; c=spend(g); return dict(later_inc=e['hits'],later_exp=e['expected'],later_p=e['p'],later_saved=s,later_spent=c,later_net=s-c)
E={}
for k,g in seen.items(): h,p=jc.caught(g,ev1,units,W,need_job=False); E[k]=(int(h.sum()),jc.core.poisson.sf(h.sum()-1,p.sum()) if h.any() else 1.)
E=pd.DataFrame(E,index=['hits','p']).T; O=pd.DataFrame({k:outcome(later[k]) for k in seen}).T; T=T.join(O).join(R); T['events']=E.hits; T.to_csv(P+'l2_all.csv'); M=T[T.index.str.startswith('model')]; say(M.drop(columns=['saved_high','cut_short','later_cut_short']).round(3).to_string()); C=[]
for seed in (0,1,2):
    for b in B:
        ks=[k for k in seen if (k.startswith('model') and k.endswith(f'|{seed}|{b}')) or (not k.startswith('model') and rate[k]<=b)]; e=E.loc[ks]; e=e[e.p<.05].sort_values('hits',ascending=False); q=T.loc[ks,['hits','jobs','expected','p','notifications']+G2]; pl=q.drop(columns=G2)
        for s,k in (('events',e.index[0] if len(e) else None),('jobs',jc.choose(pl,family=1)[0]),('test 1',jc.choose(pl)[0]),('tests 1 and 2',jc.choose(q)[0])): C.append(dict(seed=seed,budget=b,standard=s,candidates=len(ks),pick=k or 'none',later_inc=O.later_inc.get(k,0) if k else 0,later_net=O.later_net.get(k,0.) if k else 0.))
C=pd.DataFrame(C); C.to_csv(P+'l2_choice.csv',index=False); say(C.round(1).to_string(index=False)); say(C.assign(deployed=C.pick!='none',model=C.pick.str.startswith('model')).groupby('standard')[['deployed','model','later_inc','later_net']].sum().to_string())
rng=np.random.default_rng(0); A=[]; LI=jc.incidents(pd.read_parquet(P+'losses.parquet').S.values,30)
for (nm,seed,tag,lt),g in pos.groupby(['model','seed','tag','late']):
    if (tag=='cv')==(lt==1): continue
    n=z[f'hist|{nm}|{seed}|{tag}|{lt}'].astype(float); c=np.r_[0,np.cumsum(n)]; b=np.clip(np.searchsorted(HB,g.score.values,'right')-1,0,len(n)-1); r=(c[b]+n[b]/2)/c[-1]; v=pd.Series(r).groupby(g.loss.values).mean(); v=v.groupby(LI[v.index]).mean().values; q=[rng.choice(v,len(v)).mean() for _ in range(2000)]; A.append(dict(model=nm,seed=seed,period='later' if lt else 'selection',auc=v.mean(),lo=np.quantile(q,.025),hi=np.quantile(q,.975),incidents=len(v)))
A=pd.DataFrame(A); A.to_csv(P+'l2_auc.csv',index=False); say(A.round(3).to_string(index=False)); n=last.inc.nunique()
say('I1 largest later AUROC, mean over seeds',round(A[A.period=='later'].groupby('model').auc.mean().max(),3)); say('I2 models picked by both tests',int(((C.standard=='tests 1 and 2')&C.pick.str.startswith('model')).sum())); say('I3 largest share of later incidents protected by a model',round(M.later_inc.max()/n,4),'expected by chance there',round(M.later_exp[M.later_inc.idxmax()]/n,4))
