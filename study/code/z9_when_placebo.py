"""Addendum V, added later: placebo. The whole procedure (train against same-age jobs, ten blocks in turn) with a pretended loss 3, 6 or 9 h before the real one, on the same pairs.
If the effect is a sign of the coming loss it must be larger for the real loss than for the pretended ones. usage: z9_when_placebo.py"""
import sys, time, os; os.environ['OMP_NUM_THREADS']='1'; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *; from multiprocessing import Pool
O='/tmp/work/when/'; T0=time.time(); FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.]); SH=(0,3,6,9)
A=pd.read_parquet(O+'pairs.parquet'); z=np.load(O+'series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]; A=A[A.kind.str.startswith('loss')]; L=A[A.kind=='loss']; good=L.id[(L.S-L.a)>=(9+3.75)*3600]; A=A[A.id.isin(good)].reset_index(drop=True); c=A.unit.values.astype('i8')*10**9+A.job.values; j=np.minimum(np.searchsorted(key,c),len(key)-1); A=A[key[j]==c].reset_index(drop=True); print('pairs',int((A.kind=='loss').sum()),'incidents',A.inc.nunique())
seg=np.unique(np.searchsorted(key,A.unit.values.astype('i8')*10**9+A.job.values)); n=en[seg]-st[seg]; new=np.r_[0,np.cumsum(n)]; idx=np.concatenate([np.arange(a,b) for a,b in zip(st[seg],en[seg])]); X,t=X[idx],t[idx]; key=key[seg]; st,en=new[:-1],new[1:]; F=changes(X,t,st,en,FLOOR,LAG,FAR); TAB={}
for h in SH:
    B=A.assign(S=A.S-h*3600); U=table(B,key,st,en,t); m=B.set_index('pid'); U['kind']=m.kind.reindex(U.pid).values; U['part']=m.part.reindex(U.pid).values.astype(int); TAB[h]=(B,U)
both=set.intersection(*[set(TAB[h][1].pid[TAB[h][1].kind=='loss']) for h in SH]); ids=set(A.id[A.pid.isin(both)]); print('pairs usable at every shift',len(both),'incidents',A.inc[A.pid.isin(both)].nunique(),round(time.time()-T0))
for h in SH: B,U=TAB[h]; TAB[h]=(B[B.id.isin(ids)],U[U.pid.isin(set(B.pid[B.id.isin(ids)]))].reset_index(drop=True))
def job(a):
    h,how,s=a; B,U=TAB[h]; q=np.full(len(U),np.nan)
    for b in range(10):
        k=(U.part//2==b).values; V=weights(U[~k],B,s)
        if how=='same age only': V=V[V.cell!=1].copy(); V['w']*=len(V)/V.w.sum()
        q[k]=tree(F,V,s).predict_proba(F[U.row.values[k]])[:,1]
    return h,how,s,compare(when(U,q),B)
if __name__=='__main__':
    with Pool(4) as p: R=p.map(job,[(h,w,s) for w in ('same age only','main') for h in SH for s in (0,1,2)],chunksize=1)
    rng=np.random.default_rng(0); out=[]; G={}
    for w in ('same age only','main'):
        for h in SH: o,g=summary([x for a,b,s,x in R if (a,b)==(h,w)],rng); G[w,h]=g.d; out.append(dict(trained=w,shift_h=h,**o))
        for h in SH[1:]: x=(G[w,0]-G[w,h]).dropna(); print(w,'real minus pretended',h,'h earlier',[round(float(v),3) for v in ci(x,rng)],len(x))
        x=(G[w,0]-pd.concat([G[w,h] for h in SH[1:]],axis=1).mean(axis=1)).dropna(); print(w,'real minus the mean of the pretended',[round(float(v),3) for v in ci(x,rng)])
    R=pd.DataFrame(out); R.to_csv(O+'v_placebo.csv',index=False); print(R.round(3).to_string()); print(round(time.time()-T0))
