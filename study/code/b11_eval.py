"""Addendum B, step B4: is there a signal at job time once the model is trained on the time of loss? For every reachable interrupted job (test period): best score of the failing node in a window before clock S against 4,000 random windows of the same test block with the same number of slots. Mean over incidents, bootstrap by incident; difference to the released model on the same incidents.
Second table: score of single slots by distance to S. usage: b11_eval.py SEED"""
import sys, glob, pickle, json; sys.path.insert(0,'/tmp/work/code'); from common import *
seed=int(sys.argv[1]); rng=np.random.default_rng(1); D='/tmp/replay/work/rep/'; R=[np.load(f) for f in sorted(glob.glob(D+'rows/*.npz'))]; rn=np.concatenate([q['n'] for q in R]).astype('i8'); rt=np.concatenate([q['t'] for q in R]).astype('i8'); rA=np.concatenate([q['A'] for q in R]); rB=np.concatenate([q['B'] for q in R]); rk=rn*T+rt; o=np.argsort(rk); rk,rt,rA,rB=rk[o],rt[o],rA[o],rB[o]; rb=block[rt]
W=pd.read_parquet('/tmp/work/b8_want.parquet'); W['k']=W.n*T+W.t; i=np.minimum(np.searchsorted(rk,W.k),len(rk)-1); W['i']=np.where(rk[i]==W.k,i,-1); W=W[W.i>=0]; W['b']=block[W.t]
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); c3=W[W.kind==3].sort_values(['uid','t']); full=c3.groupby('uid').i.transform('size')==5; c3=c3[full]; CW={f:x.i.values.reshape(-1,5) for f,x in c3.groupby('b') if f>=153}
j=W[(W.kind==2)&(W.b>=153)].copy(); j['S']=b.S.reindex(j.uid).where(lambda s:s.notna(),b.e.reindex(j.uid)).values; j['a']=b.a.reindex(j.uid).values; j['inc']=b.inc.reindex(j.uid).values; j['close']=(j.t+t0+1)*900.; j['d']=(j.S-j.close)/60; run=j[j.close>j.a]
def load(v,q,s):
    f=D+(f'm_main_{q}_{s}.pkl' if v=='V0' and seed==0 else f'loss/{v}_{seed}_{q}_{s}.pkl')
    try: return pickle.load(open(f,'rb'))
    except FileNotFoundError: return None
VV=['V0','P','P2','V1','V2','V3']; X=dict(A=rA,B=rB,C=np.concatenate([rA,rB],1)); out={}; tab=[]; used=np.zeros(len(rk),bool); used[j.i.values]=True
for w in CW.values(): used[w.ravel()]=True
BINS=[(0,15),(15,30),(30,60),(60,90),(90,180),(180,360),(360,720),(720,1440)]; tm=[]
for v in VV:
    for s in 'ABC':
        P=np.full(len(rk),np.nan)
        for q in range(153,159):
            m=load(v,q,s); k=np.flatnonzero(used&(rb==q))
            if m is None: continue
            P[k]=m.predict_proba(X[s][k])[:,1]
        if np.isnan(P[used&(rb>=153)]).any(): print('incomplete, skipped:',v,s); continue
        def auc(sel):
            r=[]
            for (u,n),x in sel.groupby(['uid','n']):
                f=x.b.iloc[0]; z_=P[x.i.values]; w=P[CW[f]][:,:min(len(z_),5)].max(1); a=z_.max() if len(z_)<=5 else np.sort(z_)[-1]; r.append((u,x.inc.iloc[0],(w<a).mean()+.5*(w==a).mean()))
            return pd.DataFrame(r,columns=['u','inc','auc']).groupby('inc').auc.mean()
        g=auc(run[(run.d>=15)&(run.d<=90)]); out[v,s]=g; bt=[g.values[rng.integers(0,len(g),len(g))].mean() for _ in range(2000)]; tab.append((v,s,len(g),g.mean(),*np.quantile(bt,[.025,.975])))
        cs_={f:np.sort(P[CW[f][:,0]]) for f in CW}
        for lo,hi in BINS:
            for nm,Y in (('job running',run),('any',j)):
                y=Y[(Y.d>=lo)&(Y.d<hi)]
                if not len(y): continue
                a=np.array([np.searchsorted(cs_[f],p,'left')/len(cs_[f])*.5+np.searchsorted(cs_[f],p,'right')/len(cs_[f])*.5 for f,p in zip(y.b,P[y.i.values])]); g2=pd.Series(a).groupby(y.inc.values).mean(); tm.append((v,s,nm,lo,hi,len(g2),g2.mean(),g2.std()/len(g2)**.5))
Tb=pd.DataFrame(tab,columns='variant set incidents auc lo hi'.split())
for v in VV:
    for s in 'ABC':
        if (v,s) in out and ('V0',s) in out:
            d=(out[v,s]-out['V0',s]).dropna(); bt=[d.values[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]; k=(Tb.variant==v)&(Tb.set==s); Tb.loc[k,'diff']=d.mean(); Tb.loc[k,'dlo'],Tb.loc[k,'dhi']=np.quantile(bt,[.025,.975])
print('seed',seed); print(Tb.round(3).to_string()); tm=pd.DataFrame(tm,columns='variant set jobs lo hi incidents auc se'.split()); tm.to_parquet(f'/tmp/work/b11_time_{seed}.parquet'); Tb.to_parquet(f'/tmp/work/b11_{seed}.parquet')
t_=tm[tm.jobs=='any']; print(t_.assign(bin=t_.lo.astype(str)+'-'+t_.hi.astype(str)).pivot_table(index=['variant','set'],columns='bin',values='auc').reindex(columns=[f'{a}-{b}' for a,b in BINS]).round(3).to_string()); print(t_[(t_.variant=='V0')&(t_.set=='C')][['lo','hi','incidents','se']].round(3).to_string())
