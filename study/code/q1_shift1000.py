"""Negative control with 1,000 shifts on Mira or Theta: how often does each standard deploy one of the real rules after all warnings were moved by one random time around the selection period?
The windows of the losses are moved instead of the warnings, which gives the same numbers (checked for one shift). usage: q1_shift1000.py mira|theta [shifts]"""
import sys, json, numpy as np, pandas as pd, time
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SYS=sys.argv[1]; N=int(sys.argv[2]) if len(sys.argv)>2 else 1000; D='/tmp/work/'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); rng=np.random.default_rng(1); T0=time.time(); G2=['saved','saved_low','saved_high','spent']
CK={'mira':jc.checkpoint_minutes(16,4,240,share=.3,nodes_per_link=128),'theta':jc.checkpoint_minutes(208,1,172,share=.3)}[SYS]; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,cut,units=meta['t0'],meta['cut'],int(meta['n_units'])
L=pd.read_parquet(f'{D}x2_{SYS}_losses.parquet').sort_values('S').drop_duplicates(['a','E','nodes'],ignore_index=True); L['inc']=jc.incidents(L.S.values,W.incident_gap); M=L[(L.S>=t0)&(L.S<cut)].reset_index(drop=True); M['job']=np.arange(len(M)) if 'job' not in M else M.job
A={k:g[(g.t>=t0)&(g.t<cut)] for k,g in pd.read_parquet(f'{D}x2_{SYS}_alerts.parquet').groupby('rule')}; rate={k:jc.notifications(g.t.values,W)/((cut-t0)/DAY) for k,g in A.items()}; A={k:g for k,g in A.items() if len(g) and rate[k]<=max(B)}; J=pd.read_parquet(f'{D}x2_{SYS}_jobs.parquet'); worth=jc.break_even(M,J[J.a<cut],CK,W); sp={k:jc.actions(g[g.job>=0][['t','job','nodes']],CK,W)[1] for k,g in A.items()}; note={k:rate[k]*(cut-t0)/DAY for k in A}; print(SYS,'rules',len(A),'losses',len(M),'incidents',M.inc.nunique(),flush=True)
src=open(D+'code/m2_select.py').read(); a=src.index('def shifted_scores('); exec(compile(src[a:src.index('\nsh=',a)],'fast','exec'))
sh=rng.uniform(3*DAY,(cut-t0)-3*DAY,N); SX={k:shifted_scores(g,M,units,sh,t0,cut,sp[k]) for k,g in A.items()}; print('shifted',round(time.time()-T0),'s',flush=True)
k0=max(A,key=lambda k:len(A[k])); chk=jc.score({k0:A[k0].assign(t=t0+(A[k0].t-t0+sh[0])%(cut-t0))},M,units,W,spent={k0:sp[k0]},checkpoint=CK,typical=worth['benefit']).iloc[0]; print('check',{c:(round(float(chk[c]),6),round(float(SX[k0][c].iloc[0]),6)) for c in ('hits','jobs','expected','p','saved','saved_low','saved_high')})
R=[]; cols=['hits','jobs','expected','p','saved','saved_low','saved_high','spent']; cube=np.stack([SX[k][cols].values for k in A]); names=list(A)
for i in range(N):
    x=pd.DataFrame(cube[:,i,:],columns=cols,index=names); x['notifications']=[note[k] for k in names]
    for b in B:
        q=x.loc[[k for k in names if rate[k]<=b]]
        if len(q): R.append((b,jc.choose(q.drop(columns=G2),family=1)[0] is not None,jc.choose(q.drop(columns=G2))[0] is not None,jc.choose(q)[0] is not None))
R=pd.DataFrame(R,columns=['budget','limit per rule','test 1','tests 1 and 2']); T=R.groupby('budget').mean(); T.loc['all']=R.drop(columns='budget').mean(); T.to_csv(f'{D}q1_{SYS}_false1000.csv'); print(T.round(4).to_string()); print('seconds',round(time.time()-T0))
