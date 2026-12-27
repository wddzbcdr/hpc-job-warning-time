"""Addendum M: models for Stampede. Training rows, forward-chained fits (0-30%, 0-45%, 0-60%), scores of all half-hourly rows after 30%.
usage: m1_learn.py rows PART PARTS | fit SEED THREADS | score PART PARTS THREADS"""
import sys, os, glob, json, time, pickle, numpy as np, pandas as pd
MODE=sys.argv[1]; TH=sys.argv[-1] if MODE!='rows' else '1'; os.environ['OMP_NUM_THREADS']=TH; sys.path.insert(0,'/tmp/work/code')
P='/tmp/work/fresco/'; O=P+'m/'; os.makedirs(O,exist_ok=True); DAY=86400.; T0=time.time()
slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).slot; t0,t1=float(slots.min()*600),float(slots.max()*600+600); c30,c45,cut=[t0+q*(t1-t0) for q in (.30,.45,.60)]
USE=['cpu','mem','memc','nfs','blk','dm30','dm60','cpumean','cpumin','mempeak','cpudev','memdev']; JOB=['elapsed','left','nodes','queue','user1','user7','user30','host7','host30','host90','all24']; COL=USE+JOB; SETS={'usage':list(range(12)),'job':list(range(12,23)),'both':list(range(23))}
files=sorted(glob.glob(P+'feat/*.parquet'))
if MODE!='fit':
    d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','user','q','a','e','lim','nh','st']); units=np.sort(d.host.unique()); L=pd.read_parquet(P+'k_losses.parquet'); L['host']=units[L.unit.values]
    nf=d[d.st=='NODE_FAIL']; Q={q:i for i,q in enumerate(sorted(d.q.dropna().astype(str).unique()))}; J=d.drop_duplicates('jid').sort_values('jid'); jid=J.jid.values; ja,je,jl,jn,ju=[J[k].values.astype('f8') for k in ('a','e','lim','nh','user')]; jq=J.q.astype(str).map(Q).fillna(-1).values.astype('f4'); del d
    hist=lambda x,c: np.sort(x[c].values.astype('f8')*1e11+x.e.values); fu=hist(nf.drop_duplicates('jid'),'user'); fh=hist(nf.drop_duplicates(['jid','host']),'host'); fa=np.sort(nf.drop_duplicates('jid').e.values.astype('f8'))
    def count(f,k,t,days): return (np.searchsorted(f,k*1e11+t,'left')-np.searchsorted(f,k*1e11+t-days*DAY,'left')).astype('f4')
    def rows(f):
        r=pd.read_parquet(f); t=r.t.values.astype('f8'); h=r.host.values.astype('f8'); i=np.searchsorted(jid,r.jid.values); X=np.empty((len(r),23),'f4')
        for n,c in enumerate(USE): X[:,n]=r[c].values
        X[:,12]=(t-ja[i])/3600; X[:,13]=jl[i]/60-X[:,12]; X[:,14]=jn[i]; X[:,15]=jq[i]; u=ju[i]
        for n,w in ((16,1),(17,7),(18,30)): X[:,n]=count(fu,u,t,w)
        for n,w in ((19,7),(20,30),(21,90)): X[:,n]=count(fh,h,t,w)
        X[:,22]=np.searchsorted(fa,t,'left')-np.searchsorted(fa,t-DAY,'left'); return r,t,X
    # loss of the same host and job 15 to 90 min later; banned: 15 min before to 24 h after a loss of the host
    o=np.argsort(L.host.values*1e11+L.S.values,kind='stable'); lk=(L.host.values*1e11+L.S.values)[o]; lj=L.job.values[o]
    def label(h,j,t):
        k=h*1e11+t; y=np.full(len(t),-1,'i4'); a,b=np.searchsorted(lk,k+15*60,'left'),np.searchsorted(lk,k+90*60,'right')
        for i in np.flatnonzero(b>a):
            for q in range(a[i],b[i]):
                if lj[q]==j[i]: y[i]=o[q]; break
        ban=np.searchsorted(lk,k+15*60,'left')>np.searchsorted(lk,k-DAY,'left'); return y,ban
if MODE=='rows':
    for f in files[int(sys.argv[2])::int(sys.argv[3])]:
        m=os.path.basename(f)[:7]; g=O+f'rows_{m}.npz'
        if os.path.exists(g): continue
        r,t,X=rows(f)
        if t.min()>=cut: continue
        y,ban=label(r.host.values.astype('f8'),r.jid.values,t); z=np.random.default_rng(int(m.replace('-',''))).random(len(t)); s=(t<cut)&((y>=0)|((z<.09)&~ban)); np.savez(g,X=X[s],t=t[s],y=y[s],draw=(z[s]/.03).astype('i1')); print(m,len(t),'positive',int((y[s]>=0).sum()),'kept',int(s.sum()),round(time.time()-T0),flush=True)
elif MODE=='fit':
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB; seed=int(sys.argv[2]); Z=[np.load(f) for f in sorted(glob.glob(O+'rows_*.npz'))]; keep=[(z['y']>=0)|(z['draw']==seed) for z in Z]; X,t,y=[np.concatenate([z[k][s] for z,s in zip(Z,keep)]) for k in ('X','t','y')]; M={}; print('rows',len(t),'positive',int((y>=0).sum()),'losses with a row',len(np.unique(y[y>=0])),flush=True)
    for tag,end in (('a',c30),('b',c45),('f',cut)):
        for nm,cols in SETS.items():
            s=t<end; p=y[s]>=0; w=np.where(p,.01*(~p).sum()/p.sum(),1.); M[(nm,seed,tag)]=HGB(learning_rate=.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.,early_stopping=False,random_state=seed).fit(X[np.ix_(s,cols)],p,sample_weight=w)
        print('fitted',seed,tag,int(s.sum()),int(p.sum()),round(time.time()-T0),flush=True)
    pickle.dump(M,open(O+f'models_{seed}.pkl','wb'))
else:
    from numba import set_num_threads; import fasttree; set_num_threads(int(TH)); M={}; [M.update(pickle.load(open(f,'rb'))) for f in sorted(glob.glob(O+'models_*.pkl'))]; F={k:fasttree.flatten(v) for k,v in M.items()}
    for f in files[int(sys.argv[2])::int(sys.argv[3])]:
        m=os.path.basename(f)[:7]; g=O+f'score_{m}.npz'
        if os.path.exists(g): continue
        r,t,X=rows(f); s=t>=c30
        if not s.any(): continue
        X,t=X[s],t[s]; y,ban=label(r.host.values.astype('f8')[s],r.jid.values[s],t); out={}
        for seed in (0,1,2):
            for nm,cols in SETS.items():
                v=np.empty(len(t),'f4')
                for tag,k in (('a',t<c45),('b',(t>=c45)&(t<cut)),('f',t>=cut)):
                    if k.any(): v[k]=fasttree.score(F[(nm,seed,tag)],X[k] if not k.all() else X,cols)
                out[f'{nm}|{seed}']=v
        np.savez(g+'.t.npz',t=t.astype('i8'),host=r.host.values[s].astype('i4'),jid=r.jid.values[s],y=y,ban=ban,**out); os.replace(g+'.t.npz',g); print(m,len(t),round(time.time()-T0),flush=True)
