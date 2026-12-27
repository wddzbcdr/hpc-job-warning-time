"""Addendum N: does a score say which running job is at risk (compare with other units at the same time) or when it will be hit
(compare with the same job on the same unit 3 to 24 h before the loss, corrected by jobs that did not fail)? usage: n1_who_when.py stampede|mira|theta [wall: match size and requested time within a quarter, added after the first results]"""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SYS=sys.argv[1]; WALL=len(sys.argv)>2; rng=np.random.default_rng(0); H0,H1,B0,B1=15,90,180,1440; NC=20; say=lambda *x: print(*x,flush=True); D='/tmp/work/'
def pick(Lo,C):
    '''up to NC control pairs per loss: same period, nodes within a factor of two, at least as old as the lost job was'''
    out=[]; C=C.sort_values('nodes').reset_index(drop=True); n=C.nodes.values
    for r in Lo.itertuples():
        F_=1.25 if WALL else 2.; lo,hi=np.searchsorted(n,r.nodes/F_,'left'),np.searchsorted(n,r.nodes*F_,'right')
        if hi<=lo: continue
        i=rng.integers(lo,hi,20000 if WALL else 4000); i=np.unique(i[(C.age.values[i]>=r.S-r.a)&(C.late.values[i]==r.late)&((np.abs(np.log(C.wall.values[i]/r.wall))<=np.log(1.25)) if WALL else True)]); i=rng.permutation(i)[:NC]; out.append(pd.DataFrame(dict(id=r.Index,inc=r.inc,late=r.late,unit=C.unit.values[i],job=C.job.values[i],a=C.a.values[i],S=C.a.values[i]+r.S-r.a)))
    return pd.concat(out,ignore_index=True)
if SYS=='stampede':
    P=D+'fresco/'; d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','last','nh','st','lim']); hosts=np.sort(d.host.unique()); d['nodes']=d.nh.fillna(1).clip(lower=1); slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).slot; t0,t1=float(slots.min()*600),float(slots.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0)
    L=pd.read_parquet(P+'k_losses.parquet'); L=L[L.S>=c30].copy(); L['late']=L.S>=cut; L['unit']=hosts[L.unit.values]; L['wall']=d.drop_duplicates('jid').set_index('jid').lim.reindex(L.job.values).values; C=d[(d.st.astype(str)!='NODE_FAIL')&(d.a>=c30)&(d['last']-d.a>=7200)]; C=pd.DataFrame(dict(unit=C.host.values,job=C.jid.values,a=C.a.values.astype(float),age=(C['last']-C.a).values.astype(float),nodes=C.nodes.values,wall=C.lim.values,late=C.a.values>=cut)); C=C[C.late|(C.a+C.age<cut)]; Q=pick(L,C); say('losses',len(L),'control pairs',len(Q))
    F=sorted(glob.glob(P+'m/score_*.npz')); Z=[np.load(f) for f in F]; t=np.concatenate([z['t'] for z in Z]).astype('f8'); h=np.concatenate([z['host'] for z in Z]); j=np.concatenate([z['jid'] for z in Z]); slot=(t//1800).astype('i8'); so=np.argsort(slot,kind='stable'); ss=slot[so]; NAMES=[(nm,s) for nm in ('usage','job','both') for s in (0,1,2)]
    want=np.flatnonzero(np.isin(j,np.unique(np.r_[L.job.values,Q.job.values]))); w=pd.DataFrame(dict(row=want,unit=h[want],job=j[want],t=t[want]))
    def rows(X): x=X[['id','inc','late','unit','job','S','a']].merge(w,on=['unit','job']); x['lead']=(x.S-x.t)/60; return x[x.t>=x.a]
    R=rows(L.assign(id=L.index)); K=rows(Q); K['pid']=pd.factorize(pd.MultiIndex.from_frame(K[['id','unit','job']]))[0]; R['pid']=R.id
    haz=R[(R.lead>=H0)&(R.lead<=H1)].reset_index(drop=True); a_,b_=np.searchsorted(ss,slot[haz.row.values],'left'),np.searchsorted(ss,slot[haz.row.values],'right'); other=so[(a_[:,None]+(rng.random((len(haz),300))*(b_-a_)[:,None]).astype('i8'))]; same=h[other]==h[haz.row.values][:,None]
    def load(nm,s): return np.concatenate([z[f'{nm}|{s}'] for z in Z])
    look=lambda v,x: v[x.row.values]; others=lambda v: np.where(same,np.nan,v[other])
else:
    P=f'{D}learn/{SYS}_'; z=np.load(P+'in.npz'); base,jat,holder,jn,ja,je,jw=float(z['base']),z['jat'],z['holder'],z['jn'],z['ja'],z['je'],z['jw']; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); T0,T1=meta['t0']-base,meta['t1']-base; c30,cut=T0+.3*(T1-T0),meta['cut']-base; HF=int(np.ceil(c30/3600)); L=pd.read_parquet(P+'losses.parquet'); L['inc']=jc.incidents(L.S.values,30); L=L.assign(S=L.S0,a=L.a0); L=L[(L.S>=c30)&(L.S<T1)].copy(); L['late']=L.S>=cut; L=L.reset_index(drop=True); ji=np.array([int(np.flatnonzero((np.abs(ja-r.a)<2)&(jn==r.nodes))[0]) if ((np.abs(ja-r.a)<2)&(jn==r.nodes)).any() else -1 for r in L.itertuples()]); L['wall']=np.where(ji>=0,jw[ji],np.nan)
    lost=set(zip(np.round(L.a.values),L.nodes.values)); ok=np.flatnonzero((ja>=c30)&(je-ja>=7200)&(je<T1)&((ja>=cut)|(je<cut))); ok=ok[[(round(ja[i]),jn[i]) not in lost for i in ok]]; ok=rng.permutation(ok)[:60000]; hh=np.minimum(np.ceil(ja[ok]/3600).astype(int)+1,len(jat)-1); U=np.full(len(ok),-1)
    for q in range(len(ok)): c=np.flatnonzero(jat[hh[q]]==ok[q]); U[q]=-1 if not len(c) else rng.choice(np.flatnonzero(holder==rng.choice(c)))
    g=U>=0; C=pd.DataFrame(dict(unit=U[g],job=ok[g],a=ja[ok[g]],age=(je-ja)[ok[g]],nodes=jn[ok[g]],wall=jw[ok[g]],late=ja[ok[g]]>=cut)); Q=pick(L,C); say('losses',len(L),'control pairs',len(Q))
    def rows(X):
        out=[]
        for r in X.itertuples(): k=np.arange(max(int(np.ceil(r.a/3600)),HF,int(np.floor(r.S/3600))-25),int(np.floor(r.S/3600))+1); out.append(np.c_[np.full(len(k),r.Index),k])
        o=np.concatenate(out); x=X.loc[o[:,0].astype(int)].reset_index(drop=True); x['h']=o[:,1].astype(int); x['lead']=(x.S-x.h*3600.)/60; return x
    L=L.assign(pid=L.index,id=L.index); R=rows(L); Q['pid']=np.arange(len(Q)); K=rows(Q); haz=R[(R.lead>=H0)&(R.lead<=H1)].reset_index(drop=True); other=rng.integers(0,int(z['NU']),(len(haz),300)); same=other==haz.unit.values[:,None]; NAMES=[(nm,s) for nm in ('job','hw','both') for s in (0,1,2)]
    def load(nm,s): return np.load(P+f'full_{nm}_{s}.npy',mmap_mode='r')
    look=lambda v,x: np.asarray(v[x.h.values-HF,x.unit.values],float); others=lambda v: np.where(same,np.nan,np.asarray(v[(haz.h.values-HF)[:,None],other],float))
say('hazard rows',len(haz),'losses with one',haz.pid.nunique())
def mean_ci(v,inc):
    g=pd.Series(v).groupby(np.asarray(inc)).mean().dropna().values; b=[rng.choice(g,len(g)).mean() for _ in range(2000)] if len(g) else [np.nan]; return g.mean() if len(g) else np.nan,*np.quantile(b,[.025,.975]),len(g)
def when(X,s):
    '''per pair: share of its earlier rows with a lower score, averaged over the hazard rows'''
    x=X.assign(s=s); x=x[np.isfinite(x.s)]; a,b=x[(x.lead>=H0)&(x.lead<=H1)],x[(x.lead>=B0)&(x.lead<=B1)]; n=b.groupby('pid').size(); b=b[b.pid.isin(n[n>=2].index)]; m=a[['pid','s']].merge(b[['pid','s']],on='pid',suffixes=('','_b')); r=((m.s_b<m.s)+.5*(m.s_b==m.s)).groupby(m.pid).mean(); return r
meta_R,meta_K=R.drop_duplicates('pid').set_index('pid'),K.drop_duplicates('pid').set_index('pid'); T=[]; V=[]
for nm,s in NAMES:
    v=load(nm,s); hs=look(v,haz); o=others(v); f=np.isfinite(o); who=pd.Series(((o<hs[:,None])&f).sum(1)+.5*((o==hs[:,None])&f).sum(1))/f.sum(1); who=who.groupby(haz.pid.values).mean(); wl=when(R,look(v,R)); wk=when(K,look(v,K))
    V.append(pd.DataFrame(dict(who=who,when=wl,age=wk.groupby(meta_K.loc[wk.index,'id'].values).mean())).assign(model=nm,seed=s))
    for late in (False,True):
        q=meta_R.loc[who.index]; a=mean_ci(who.values[q.late.values==late],q.inc.values[q.late.values==late]); q=meta_R.loc[wl.index]; b=mean_ci(wl.values[q.late.values==late],q.inc.values[q.late.values==late]); mk=meta_K.loc[wk.index]; c=mean_ci(wk.values[mk.late.values==late],mk.inc.values[mk.late.values==late]); T.append(dict(model=nm,seed=s,period='later' if late else 'selection',who=a[0],who_lo=a[1],who_hi=a[2],n_who=a[3],when=b[0],when_lo=b[1],when_hi=b[2],n_when=b[3],age=c[0],age_lo=c[1],age_hi=c[2],excess=b[0]-c[0]))
    say(nm,s,'done'); del v
V=pd.concat(V).rename_axis('pid').reset_index(); V['inc'],V['late']=meta_R.inc.reindex(V.pid).values,meta_R.late.reindex(V.pid).values; V.to_parquet(D+f'n1_{SYS}{"_wall" if WALL else ""}_loss.parquet')
T=pd.DataFrame(T); T.to_csv(D+f'n1_{SYS}{"_wall" if WALL else ""}.csv',index=False); say(T.round(3).to_string(index=False)); say(T.groupby(['period','model'])[['who','when','age','excess']].mean().round(3).to_string())
