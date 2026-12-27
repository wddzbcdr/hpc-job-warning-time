"""Learned models for Mira and Theta (addendum I): features at every full hour for every unit with a job, forward-chained training, top scores kept for alert choice.
usage: l1_learn.py mira|theta THREADS"""
import sys, os, json, time, pickle, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/work/code')
os.environ['OMP_NUM_THREADS']=sys.argv[2]
from numba import njit, set_num_threads; import fasttree3 as fasttree; from sklearn.ensemble import HistGradientBoostingClassifier as HGB
SYS=sys.argv[1]; P=f'/tmp/work/learn/{SYS}_'; T0=time.time(); z=np.load(P+'in.npz'); meta=json.load(open(f'/tmp/work/x2_{SYS}_meta.json')); L=pd.read_parquet(P+'losses.parquet')
eh,u,m,f,jat,st,holder,mid,rack=[z[k] for k in ('eh','u','m','f','jat','st','holder','mid','rack')]; H=int(z['H']); NU=int(z['NU']); base=float(z['base']); ja,je,jn,jw=[z[k] for k in ('ja','je','jn','jw')]; NM=mid.max()+1; NR=rack.max()+1
t0,t1=[(meta[k]-base)/3600 for k in ('t0','t1')]; c30,c45,cut=[t0+q*(t1-t0) for q in (.30,.45,.60)]; cutm=(meta['cut']-base)/3600; print(SYS,'hours',round(t0),round(c30),round(c45),round(cut),'cut of the rules',round(cutm),round(t1)); cut=cutm
# hourly counts, cumulative along time
W=~f; cw=np.zeros((H+1,NU),'i4'); np.add.at(cw,(eh[W]+1,u[W]),1); cw=np.cumsum(cw,0,dtype='i4'); cf=np.zeros((H+1,NU),'i4'); np.add.at(cf,(eh[f]+1,u[f]),1); cf=np.cumsum(cf,0,dtype='i4')
def group(c,g,n): o=np.zeros((c.shape[0],n),'i4'); [o.__setitem__((slice(None),g[i]),o[:,g[i]]+c[:,i]) for i in range(NU)]; return o
cwm,cwr,cfm,cfr=group(cw,mid,NM),group(cw,rack,NR),group(cf,mid,NM),group(cf,rack,NR)
train=eh<c30; top=np.argsort(-np.bincount(m[train&W],minlength=len(z['names'])))[:30]; mp=np.full(len(z['names'])+1,-1,'i4'); mp[top]=np.arange(30); mm=mp[m]; print('messages kept',[str(z['names'][i]) for i in top[:8]],round(time.time()-T0))
hist=[np.zeros((24,NU),'i4') for _ in range(1)]
def since(c):
    '''hours since the last count, per hour and column'''
    d=np.diff(c,axis=0)>0; o=np.where(d,np.arange(H)[:,None],-10**6).astype('i4'); return np.maximum.accumulate(o,0)
lw,lf,lfm,lfr=since(cw),since(cf),since(cfm),since(cfr); sc=np.vstack([np.zeros((1,st.shape[1]),'i4'),np.cumsum(st,0,dtype='i4')])
evs=np.searchsorted(eh,np.arange(H+1))
JOBF=['elapsed','nodes','wall','left','starts24']; HW=[f'w_{g}_{h}' for g in ('unit','mid','rack') for h in (1,6,24,168)]+['since_w']+[f'f_{g}_{h}' for g in ('unit','mid','rack') for h in (24,168,720,8760)]+['since_f_unit','since_f_mid','since_f_rack']+[f'm{i}_1h' for i in range(30)]+[f'm{i}_24h' for i in range(30)]
COL=JOBF+HW; SETS={'job':list(range(5)),'hw':list(range(5,len(COL))),'both':list(range(len(COL)))}
def chunk(h0,h1):
    '''features of all busy units at hours h0..h1-1; only events of earlier hours count'''
    hs=np.arange(h0,h1); j=jat[h0:h1][:,holder]; hh,uu=np.nonzero(j>=0); jj=j[hh,uu]; h=hs[hh]; X=np.empty((len(h),len(COL)),'f4'); n=0
    X[:,0]=h-ja[jj]/3600; X[:,1]=jn[jj]; X[:,2]=jw[jj]/3600; X[:,3]=X[:,2]-X[:,0]; X[:,4]=sc[h,holder[uu]]-sc[np.maximum(h-24,0),holder[uu]]; n=5
    for c,g in ((cw,None),(cwm,mid),(cwr,rack)):
        k=uu if g is None else g[uu]
        for w in (1,6,24,168): X[:,n]=c[h,k]-c[np.maximum(h-w,0),k]; n+=1
    X[:,n]=np.minimum(h-lw[np.maximum(h-1,0),uu],99999); n+=1
    for c,g in ((cf,None),(cfm,mid),(cfr,rack)):
        k=uu if g is None else g[uu]
        for w in (24,168,720,8760): X[:,n]=c[h,k]-c[np.maximum(h-w,0),k]; n+=1
    for l,g in ((lf,None),(lfm,mid),(lfr,rack)): X[:,n]=np.minimum(h-l[np.maximum(h-1,0),uu if g is None else g[uu]],99999); n+=1
    lo=max(h0-24,0); e=slice(evs[lo],evs[h1]); q=(mm[e]>=0)&W[e]; A=np.zeros((h1-lo+1,NU*30),'i4'); np.add.at(A,(eh[e][q]-lo+1,u[e][q].astype('i8')*30+mm[e][q]),1); A=np.cumsum(A,0,dtype='i4').reshape(-1,NU,30)
    r=h-lo; X[:,n:n+30]=A[r,uu]-A[np.maximum(r-1,0),uu]; n+=30; X[:,n:n+30]=A[r,uu]-A[np.maximum(r-24,0),uu]; n+=30; assert n==len(COL); return h,uu,X
# rows: positives are busy unit-hours 15 to 90 min before a loss of the job that holds the unit
S=L.S0.values/3600; La=L.a0.values/3600; Lu=L.unit.values.astype(int); pos={}
for i in range(len(L)):
    for h in range(int(np.ceil(max(S[i]-1.5,La[i]))),int(np.floor(S[i]-.25))+1): pos[(h,Lu[i])]=i
ban=set()
for i in range(len(L)):
    for h in range(int(np.floor(S[i]-.25)),int(np.ceil(S[i]+24))+1): ban.add((h,Lu[i]))
key=lambda h,uu: h.astype('i8')*NU+uu
pk=np.array([k[0]*NU+k[1] for k in pos],'i8'); pv=np.array(list(pos.values())); o=np.argsort(pk); pk,pv=pk[o],pv[o]; bk=np.array(sorted(k[0]*NU+k[1] for k in ban if k not in pos),'i8')
def which(k): i=np.searchsorted(pk,k); i=np.minimum(i,len(pk)-1); return np.where(pk[i]==k,pv[i],-1)
def banned(k): i=np.minimum(np.searchsorted(bk,k),len(bk)-1); return bk[i]==k
set_num_threads(int(sys.argv[2])); STEP=360; PK=P+'models.pkl'; hs0=int(np.ceil(t0)); chunks=[(a,min(a+STEP,int(cut))) for a in range(hs0,int(cut),STEP)]; rng=np.random.default_rng(0); busy=int((jat[hs0:int(cut)]>=0).sum()*(NU/jat.shape[1])); keep=1.6e6/busy; TX=[];TH=[];TL=[]
if os.path.exists(PK): M=pickle.load(open(PK,'rb')); print('models loaded',len(M),flush=True)
else:
    for a,b in chunks:
        h,uu,X=chunk(a,b); k=key(h,uu); l=which(k); s=(l>=0)|((rng.random(len(h))<keep)&~banned(k)); TX.append(X[s]); TH.append(h[s]); TL.append(l[s])
    TX=np.concatenate(TX); TH=np.concatenate(TH); TL=np.concatenate(TL); print('training rows',len(TH),'positive',int((TL>=0).sum()),'losses with a row',len(np.unique(TL[TL>=0])),'share of negatives kept',round(keep,4),round(time.time()-T0),flush=True)
    def fit(end,seed,cols):
        s=np.flatnonzero(TH<end); n=s[TL[s]<0]; r=np.random.default_rng(seed); n=n if len(n)<=10**6 else r.choice(n,10**6,replace=False); q=np.r_[s[TL[s]>=0],n]; y=TL[q]>=0; w=np.where(y,1.,keep**-1*len(s[TL[s]<0])/len(n)); w=np.where(y,w*(w[~y].sum()/y.sum())/100,w)
        return HGB(learning_rate=.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.,early_stopping=False,random_state=seed).fit(TX[np.ix_(q,cols)],y,sample_weight=w)
    M={}
    for seed in (0,1,2):
        for nm,cols in SETS.items():
            for tag,end in (('a',c30),('b',c45),('f',cut)): M[(nm,seed,tag)]=fit(end,seed,cols)
        print('fitted seed',seed,round(time.time()-T0),flush=True)
    del TX
    pickle.dump(M,open(PK,'wb'))
M={k:fasttree.flatten(v) for k,v in M.items()}
# scores: 'cv' = forward-chained scores on 30-60%, 'fin' = final model on 30-100%
top={}; pos_rows=[]; HB=np.linspace(-20,20,40001); hists={}
CP=P+'partial2.pkl'; first=int(np.ceil(c30)); H0=first; FULL={(nm,seed):np.lib.format.open_memmap(P+f'full_{nm}_{seed}.npy',mode='r+' if os.path.exists(CP) else 'w+',dtype='f2',shape=(int(t1)-H0,NU)) for nm in SETS for seed in (0,1,2)}
if not os.path.exists(CP):
    for v in FULL.values(): v[:]=np.nan
if os.path.exists(CP): first,top,pos_rows,hists=pickle.load(open(CP,'rb')); print('resume at',first,flush=True)
for a in range(first,int(t1),STEP):
    b=min(a+STEP,int(t1)); h,uu,X=chunk(a,b); k=key(h,uu); l=which(k); bn=banned(k); per=(h>=cut).astype(int); hd=holder[uu]; jj=jat[h,hd]
    for seed in (0,1,2):
        for nm,cols in SETS.items():
            fin=fasttree.score(M[(nm,seed,'f')],X,cols); out=[('fin',fin,np.ones(len(h),bool))]
            v=h<cut
            if v.any(): cv=np.empty(len(h),'f4'); e1=h<c45; 
            if v.any():
                cv[e1]=fasttree.score(M[(nm,seed,'a')],X[e1],cols) if e1.any() else 0; e2=(~e1)&v; cv[e2]=fasttree.score(M[(nm,seed,'b')],X[e2],cols) if e2.any() else 0; out.append(('cv',cv,v))
            FULL[(nm,seed)][h-H0,uu]=np.where(h<cut,cv,fin) if v.any() else fin
            for tag,s,ok in out:
                for p_ in (0,1):
                    g=ok&(per==p_)
                    if not g.any(): continue
                    kk=(nm,seed,tag,p_); hh=np.histogram(np.clip(s[g&(l<0)&~bn],-20,20),HB)[0]; hists[kk]=hists.get(kk,0)+hh
                    i=np.flatnonzero(g); q=i if len(i)<=4000 else i[np.argpartition(-s[i],4000)[:4000]]; top.setdefault(kk,[]).append(np.c_[h[q],uu[q],s[q],jj[q]])
                g=ok&(l>=0)
                for i in np.flatnonzero(g): pos_rows.append((nm,seed,tag,int(per[i]),int(l[i]),int(h[i]),float(s[i])))
    if ((a-int(np.ceil(c30)))//STEP)%20==19: pickle.dump((b,top,pos_rows,hists),open(CP+'.t','wb')); os.replace(CP+'.t',CP); print('scored to',b,round(time.time()-T0),flush=True)
np.savez_compressed(P+'scores.npz',**{'top|'+'|'.join(map(str,k)):np.concatenate(v).astype('f8') for k,v in top.items()},**{'hist|'+'|'.join(map(str,k)):v for k,v in hists.items()},bins=HB)
pd.DataFrame(pos_rows,columns='model seed tag late loss hour score'.split()).to_parquet(P+'pos.parquet'); print('done',round(time.time()-T0))
