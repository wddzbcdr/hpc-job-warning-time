"""Addendum V, added later: is the small effect of the model trained only against jobs of the same age a sign in time, or does the score just tell the type of job better as the job gets older?
For every row of a lost pair: share of its controls with a lower score at the same age. A sign in time means that this share is higher 15 to 90 min before the loss than 3 to 24 h before it.
usage: z8_when_sameage.py"""
import sys, time, os; os.environ['OMP_NUM_THREADS']='1'; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *; from multiprocessing import Pool
O='/tmp/work/when/'; T0=time.time(); FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.])
A=pd.read_parquet(O+'pairs.parquet'); m=A.set_index('pid'); z=np.load(O+'series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]; W=pd.read_parquet(O+'rows.parquet'); W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); U=W[W.kind.str.startswith('loss')].reset_index(drop=True)
U['lead']=(m.S.reindex(U.pid).values-t[U.row.values])/60; U['id']=m.id.reindex(U.pid).values; U['inc']=m.inc.reindex(U.pid).values; U['ctl']=(U.kind!='loss').values
seg=np.unique(np.searchsorted(st,U.row.values,'right')-1); n=en[seg]-st[seg]; new=np.r_[0,np.cumsum(n)]; idx=np.concatenate([np.arange(a,b) for a,b in zip(st[seg],en[seg])]); X,t=X[idx],t[idx]; w_=np.searchsorted(st[seg],U.row.values,'right')-1; U['row']=new[w_]+U.row.values-st[seg][w_]; st,en=new[:-1],new[1:]; F=changes(X,t,st,en,FLOOR,LAG,FAR)
U['bin']=np.round(U.lead/30).astype(int); BIN=[(15,90),(180,360),(360,720),(720,1440)]
def train(U,s,how):
    V=weights(U,A,s)
    if how=='same age only': V=V[V.cell!=1].copy(); V['w']*=len(V)/V.w.sum()
    return V
def job(a):
    how,s,des=a; q=np.full(len(U),np.nan)
    if des=='blocks':
        for b in range(10): k=(U.part//2==b).values; q[k]=tree(F,train(U[~k],s,how),s).predict_proba(F[U.row.values[k]])[:,1]
    else: k=(U.part>=12).values; q[k]=tree(F,train(U[~k],s,how),s).predict_proba(F[U.row.values[k]])[:,1]
    return how,s,des,q
def ranks(q):
    """per lost pair and half-hour bin: share of the controls with a lower score in the same bin"""
    x=U.assign(s=q); x=x[np.isfinite(x.s)]; a=x[~x.ctl][['id','inc','bin','lead','s']]; b=x[x.ctl][['id','pid','bin','s']].groupby(['id','pid','bin']).s.mean().reset_index(); y=a.merge(b,on=['id','bin'],suffixes=('','_c')); y['r']=(y.s_c<y.s)+.5*(y.s_c==y.s); g=y.groupby(['id','inc','bin','lead']).r.agg(['mean','size']).reset_index(); return g[g['size']>=3].rename(columns={'mean':'r'})
if __name__=='__main__':
    with Pool(4) as p: R=p.map(job,[(h,s,d) for h in ('main','same age only') for d in ('blocks','cut') for s in (0,1,2)],chunksize=1)
    print('fitted',round(time.time()-T0)); out=[]; rng=np.random.default_rng(0)
    for h in ('main','same age only'):
        for d in ('blocks','cut'):
            G=[]
            for hh,s,dd,q in R:
                if (hh,dd)!=(h,d): continue
                g=ranks(q); g['w']=[next((i for i,(a,b) in enumerate(BIN) if a<=v<=b),-1) for v in g.lead]; g=g[g.w>=0]; G.append(g.groupby(['inc','id','w']).r.mean().groupby(['inc','w']).mean().unstack())
            g=pd.concat(G).groupby(level=0).mean(); g['base']=g[[1,2,3]].mean(axis=1); c=g.dropna(subset=[0,'base']); o=dict(trained=h,design=d,incidents=len(c)); 
            for k,nm in ((0,'15-90 min'),(1,'3-6 h'),(2,'6-12 h'),(3,'12-24 h')): o[nm]=c[k].mean()
            x=ci((c[0]-c.base).values,rng); o.update(change=x[0],lo=x[1],hi=x[2]); e=c.dropna(subset=[1]); y=ci((e[0]-e[1]).values,rng); o.update(change_3_6=y[0],lo_=y[1],hi_=y[2]); out.append(o)
    R=pd.DataFrame(out); R.to_csv(O+'v_sameage.csv',index=False); print(R.round(3).to_string())
