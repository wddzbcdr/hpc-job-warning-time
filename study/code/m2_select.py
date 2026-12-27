"""Addendum M: choice at equal budgets from 30-60% of the Stampede records, one look at the last 40%. Uses the toolkit unchanged.
usage: m2_select.py [shifts] [system GB/s] [checkpoint share]"""
import sys, glob, json, time, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SHIFTS=int(sys.argv[1]) if len(sys.argv)>1 else 100; BW=float(sys.argv[2]) if len(sys.argv)>2 else 150.; SHARE=float(sys.argv[3]) if len(sys.argv)>3 else .3
P='/tmp/work/fresco/'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); CK=jc.checkpoint_minutes(32,1,BW,share=SHARE); T0=time.time(); say=lambda *x: print(*x,flush=True)
d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','nh']).rename(columns={'jid':'job','nh':'nodes'}); d['nodes']=d.nodes.fillna(1).clip(lower=1); hosts=np.sort(d.host.unique()); J=d.drop_duplicates('job').sort_values('job').reset_index(drop=True); del d
slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(slots.index.min()*600),float(slots.index.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0); sel=slots[(slots.index*600>=c30)&(slots.index*600<cut)]; late=slots[slots.index*600>=cut]; units=int(sel.median()); units2=int(late.median())
L=pd.read_parquet(P+'k_losses.parquet'); first,last=L[(L.S>=c30)&(L.S<cut)],L[L.S>=cut]; say('selection',pd.to_datetime([c30,cut,t1],unit='s').strftime('%Y-%m-%d').tolist(),'hosts per slot',units,units2,'incidents',first.inc.nunique(),last.inc.nunique())
F=sorted(glob.glob(P+'m/score_*.npz')); Z=[np.load(f) for f in F]; t=np.concatenate([z['t'] for z in Z]).astype('f8'); hi=np.searchsorted(hosts,np.concatenate([z['host'] for z in Z])).astype('i4'); job=np.concatenate([z['jid'] for z in Z]); y=np.concatenate([z['y'] for z in Z]); ban=np.concatenate([z['ban'] for z in Z]); s1=(t>=c30)&(t<cut); s2=t>=cut; slot=(t//1800).astype('i8'); say('rows',len(t),'selection',int(s1.sum()),'later',int(s2.sum()),'positive',int((y[s1]>=0).sum()),int((y[s2]>=0).sum()),round(time.time()-T0),'s')
D1,D2=(cut-c30)/DAY,(t1-cut)/DAY; nodes=J.nodes.values; jb=J.job.values
def alerts(v,m,thr): i=np.flatnonzero(m&(v>=thr)); return jc.thin(pd.DataFrame(dict(t=t[i],unit=hi[i],job=job[i])),W)
def threshold(v,b):
    '''lowest score that keeps the number of notifications in the selection period within the budget'''
    k=slot[s1]; x=v[s1]; o=np.argsort(k,kind='stable'); k,x=k[o],x[o]; q=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]); mx=np.maximum.reduceat(x,q); ts=k[q]*1800.; u=np.unique(mx); lo,hi_=0,len(u)
    while lo<hi_:
        c=(lo+hi_)//2
        if jc.notifications(ts[mx>=u[c]],W)<=b*D1: hi_=c
        else: lo=c+1
    while lo<len(u):
        a=alerts(v,s1,u[lo])
        if jc.notifications(a.t.values,W)<=b*D1: return u[lo],a
        lo+=max(1,(len(u)-lo)//2000)
    return np.inf,alerts(v,s1,np.inf)
spend=lambda v: jc.actions(pd.DataFrame(dict(t=v.t.values,job=v.job.values,nodes=nodes[np.searchsorted(jb,v.job.values)])),CK,W)
def outcome(v,N,M):
    if not len(v): return dict(inc=0,expected=0.,p=1.,jobs=0,saved=0.,spent=0.,net=0.,rate=0.)
    e=jc.evidence(v,M,N,W); s=pd.Series(jc.saved_work(v,M,W,checkpoint=CK)).groupby(M.job.values).max().sum(); c=spend(v)[1]; return dict(inc=e['hits'],expected=e['expected'],p=e['p'],jobs=e['jobs'],saved=s,spent=c,net=s-c)
worth=jc.break_even(first.drop_duplicates('job'),J[(J.a>=c30)&(J.a<cut)],CK,W); say('break-even precision',round(worth['precision'],4)); rng=np.random.default_rng(0)
def auc(v,m,N):
    '''share of ordinary rows with a lower score, averaged over the rows of a loss, then over the losses of an incident'''
    neg=np.sort(v[m&(y<0)&~ban]); i=np.flatnonzero(m&(y>=0)); r=(np.searchsorted(neg,v[i],'left')+np.searchsorted(neg,v[i],'right'))/2/len(neg); g=pd.Series(r).groupby(y[i]).mean(); g=g.groupby(L.inc.values[g.index]).mean().values; b=[rng.choice(g,len(g)).mean() for _ in range(1000)]; return dict(auc=g.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975),incidents=len(g))
cand,later,R,Q={},{},[],[]
for seed in (0,1,2):
    for nm in ('usage','job','both'):
        v=np.concatenate([z[f'{nm}|{seed}'] for z in Z])
        for per,m in (('selection',s1),('later',s2)): Q.append(dict(model=nm,seed=seed,period=per,**auc(v,m,None)))
        for b in B: thr,a=threshold(v,b); k=f'{seed}|{b}|{nm}'; cand[k]=a; later[k]=alerts(v,s2,thr); R.append(dict(seed=seed,budget=b,model=nm,threshold=thr,alerts=len(a),rate=jc.notifications(a.t.values,W)/D1,later_rate=jc.notifications(later[k].t.values,W)/D2))
        say('scored',seed,nm,round(time.time()-T0),'s')
Q=pd.DataFrame(Q); Q.to_csv(P+'m2_auc.csv',index=False); say(Q.round(3).to_string(index=False)); pd.to_pickle(dict(cand=cand,later=later),P+'m2_alerts.pkl')
sp={k:spend(a)[1] for k,a in cand.items()}; G2=['saved','saved_low','saved_high','spent']; T=jc.score(cand,first,units,W,spent=sp,checkpoint=CK,typical=worth['benefit']); R=pd.DataFrame(R); R=R.join(T.reset_index(drop=True)); O=pd.DataFrame([outcome(later[k],units2,last) for k in cand]).add_prefix('later_'); O=O.drop(columns=[c for c in O if c=='later_rate']); R=R.join(O); R.to_csv(P+'m2_rules.csv',index=False); say(R.drop(columns=['threshold','saved_high']).round(4).to_string(index=False)); C=[]
none=dict(later_inc=0,later_expected=0.,later_p=1.,later_saved=0.,later_spent=0.,later_net=0.); X=R.set_index(pd.Index(list(cand))); COLS=['hits','jobs','expected','p','notifications']+G2
def pickx(T,s,b):
    q=T.loc[[k for k in T.index if k.startswith(f'{s}|{b}|')],COLS]; return dict(zip(('per rule','test 1','tests 1 and 2'),(jc.choose(q.drop(columns=G2),family=1)[0],jc.choose(q.drop(columns=G2))[0],jc.choose(q)[0])))
for s in (0,1,2):
    for b in B:
        for st,k in pickx(T,s,b).items(): C.append(dict(seed=s,budget=b,standard=st,pick=k.split('|')[2] if k else 'none',**({c:X.loc[k,c] for c in none} if k else none)))
C=pd.DataFrame(C); C.to_csv(P+'m2_choice.csv',index=False); say(C.round(4).to_string(index=False)); say(C.assign(dep=C.pick!='none').groupby('standard')[['dep','later_inc','later_expected','later_saved','later_spent','later_net']].sum().round(2).to_string()); N=[]
def shifted_scores(al,M,N_,sh,start,stop,sp_):
    '''the same numbers as jc.score(jc.shifted(...)) for many shifts at once: the windows of the losses are moved instead of the alerts'''
    d=M[M.a.notna()]; S,a,n=[d[k].values.astype(float) for k in ('S','a','nodes')]; u=d.unit.values.astype(float); inc=pd.factorize(d.inc.values)[0]; who=pd.factorize(pd.MultiIndex.from_arrays([d.inc.values,d.job.values]))[0]; w2i=np.zeros(who.max()+1,int); w2i[who]=inc; span=stop-start
    lo=np.maximum(S-W.early*60,a); hi=S-W.late*60; ok=hi>lo; lo=np.where(ok,lo,hi); T_=np.sort(al.t.values.astype(float)); K=np.sort(al.unit.values.astype(float)*1e11+al.t.values); base=u*1e11; out=[]; need=np.asarray(CK(n),float)*60
    for s_ in sh:
        x,y=(lo-start-s_)%span+start,(hi-start-s_)%span+start; wrap=x>y; first=np.full(len(S),np.nan); cnt=np.zeros(len(S))
        for q0,q1,use,add in ((x,np.where(wrap,stop,y),np.ones(len(S),bool),0),(np.full(len(S),start),y,wrap,1)):
            i=np.searchsorted(K,base+q0,'left'); g=use&(i<len(K)); t=np.where(g,K[np.minimum(i,len(K)-1)]-base,np.inf); g&=t<=q1; first=np.where(np.isnan(first)&g,(t-start+s_)%span+start,first); cnt+=np.where(use,np.searchsorted(T_,q1,'right')-np.searchsorted(T_,q0,'left'),0)
        hit=ok&~np.isnan(first); pr=np.where(ok,1-(1-1/N_)**cnt,0.); lam=(1-np.exp(np.bincount(inc,np.log1p(-np.minimum(pr,1-1e-12))))).sum(); h=len(np.unique(inc[hit])); work=np.where(hit&(need<=S-first),first-a,0)/3600*n; j=np.zeros(who.max()+1); np.maximum.at(j,who,work); v=np.bincount(w2i,j); out.append((h,int(hit.sum()),lam,float(jc.core.poisson.sf(h-1,lam)) if h else 1.,v.sum(),jc.core.gamma_lower(v),jc.core.gamma_upper(v,worth['benefit']),sp_))
    return pd.DataFrame(out,columns=['hits','jobs','expected','p','saved','saved_low','saved_high','spent'])
sh=rng.uniform(3*DAY,(cut-c30)-3*DAY,SHIFTS) if SHIFTS else []; SX={}
if SHIFTS:
    for k,a in cand.items(): SX[k]=shifted_scores(a,first,units,sh,c30,cut,sp[k]) if len(a) else pd.DataFrame(dict(hits=0,jobs=0,expected=0.,p=1.,saved=0.,saved_low=0.,saved_high=worth['benefit']*4.7,spent=0.),index=range(SHIFTS))
    k0=max(cand,key=lambda k:len(cand[k])); chk=jc.score({k0:cand[k0].assign(t=c30+(cand[k0].t-c30+sh[0])%(cut-c30))},first,units,W,spent={k0:sp[k0]},checkpoint=CK,typical=worth['benefit']).iloc[0]; say('check of the fast shifts',{c:(round(float(chk[c]),6),round(float(SX[k0][c].iloc[0]),6)) for c in ('hits','jobs','expected','p','saved','saved_low','saved_high')},round(time.time()-T0),'s')
note=T.notifications
for i in range(SHIFTS):
    x=pd.DataFrame({k:SX[k].iloc[i] for k in cand}).T; x['notifications']=note.values
    for s in (0,1,2):
        for b in B: N.append(dict(budget=b,**{a:k is not None for a,k in pickx(x,s,b).items()}))
if N: N=pd.DataFrame(N); say(N.groupby('budget').mean().round(3).to_string(),N.drop(columns='budget').mean().round(4).to_dict()); N.groupby('budget').mean().to_csv(P+'m2_false.csv')
