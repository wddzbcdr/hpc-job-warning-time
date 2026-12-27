"""Addendum V, added after its results were known: (a) how small a share of the losses with a sign would the ten-block comparison have found?
(b) the same procedure for the last 15 minutes before the loss; (c) training only against jobs of the same age.
usage: z7_when_limits.py share|last|age   (four processes)"""
import sys, time, os; os.environ['OMP_NUM_THREADS']='1'; sys.path.insert(0,'/mnt/project-files/paper2/code'); import z_when; from z_when import *; from multiprocessing import Pool
O='/tmp/work/when/'; MODE=sys.argv[1]; T0=time.time(); FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.])
A=pd.read_parquet(O+'pairs.parquet'); m=A.set_index('pid'); z=np.load(O+'series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]
if MODE=='last':
    z_when.H0,z_when.H1=0.,15.
    def table15(A):
        j=np.searchsorted(key,A.unit.values.astype('i8')*10**9+A.job.values); P,R,H=[],[],[]
        for p,q,a,S in zip(A.pid.values,j,A.a.values,A.S.values):
            i=np.arange(st[q],en[q]); x=(S-t[i])/60; i=i[(t[i]>=a)&(((x>=0)&(x<=15))|((x>=B0)&(x<=B1)))]; P.append(np.full(len(i),p)); R.append(i); H.append((S-t[i])/60<=15)
        W=pd.DataFrame(dict(pid=np.concatenate(P),row=np.concatenate(R),hz=np.concatenate(H))); g=W.groupby('pid').hz.agg(['sum','size']); return W[W.pid.isin(g.index[(g['sum']>0)&(g['size']-g['sum']>=2)])].reset_index(drop=True)
    B_=A[A.kind.str.startswith('loss')]; j=np.minimum(np.searchsorted(key,B_.unit.values.astype('i8')*10**9+B_.job.values),len(key)-1); W=table15(B_[key[j]==B_.unit.values.astype('i8')*10**9+B_.job.values])
else: W=pd.read_parquet(O+'rows.parquet')
W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); U=W[W.kind.str.startswith('loss')].reset_index(drop=True)
seg=np.unique(np.searchsorted(st,U.row.values,'right')-1); n=en[seg]-st[seg]; new=np.r_[0,np.cumsum(n)]; idx=np.concatenate([np.arange(a,b) for a,b in zip(st[seg],en[seg])]); X,t=X[idx],t[idx]; w_=np.searchsorted(st[seg],U.row.values,'right')-1; U['row']=new[w_]+U.row.values-st[seg][w_]; keys=key[seg]; st,en=new[:-1],new[1:]; F=changes(X,t,st,en,FLOOR,LAG,FAR); print(MODE,'rows',len(U),round(time.time()-T0),flush=True)
def train(U,s):
    V=weights(U,A,s)
    if MODE=='age': V=V[V.cell!=1].copy(); V['w']*=len(V)/V.w.sum()
    return V
def blocks(F,s):
    q=np.full(len(U),np.nan)
    for b in range(10): k=(U.part//2==b).values; q[k]=tree(F,train(U[~k],s),s).predict_proba(F[U.row.values[k]])[:,1]
    return compare(when(U,q),A),q
def cut(F,s): k=(U.part>=12).values; return compare(when(U[k],tree(F,train(U[~k],s),s).predict_proba(F[U.row.values[k]])[:,1]),A)
if MODE=='share':
    cases=A[A.kind=='loss']; cases=cases[cases.pid.isin(U.pid)]; code=dict(zip(keys.tolist(),range(len(seg)))); where=np.array([code[k] for k in (cases.unit.values.astype('i8')*10**9+cases.job.values).tolist()]); incs=cases.inc.unique()
    def job(a):
        delta,phi,d=a; g=np.random.default_rng(int(1000*delta+100*phi)*1000+d); hit=set(g.permutation(incs)[:int(round(phi*len(incs)))].tolist()); Z=F.copy()
        for q,S,i in zip(where,cases.S.values,cases.inc.values):
            if i in hit: s,e=st[q],en[q]; x=X[s:e].copy(); tt=t[s:e]; late=(tt>S-90*60)&(tt<=S); old=x[tt<=S-90*60,0]; sd=np.nanstd(old) if np.isfinite(old).sum()>=3 else 0.; x[late,0]-=delta*(sd+FLOOR[0]); Z[s:e]=changes(x,tt,np.array([0]),np.array([e-s]),FLOOR,LAG,FAR)
        o=summary([blocks(Z,d%3)[0]],g)[0]; o.update(delta=delta,share=phi,draw=d); return o
    jobs=[(1.,p,d) for p in (.05,.1,.15,.2,.25) for d in range(10)]
else:
    def job(a):
        s,how=a; return how,s,(blocks(F,s)[0] if how=='blocks' else cut(F,s))
    jobs=[(s,h) for h in ('cut','blocks') for s in (0,1,2)]
if __name__=='__main__':
    with Pool(4) as p: R=[]; [(R.append(o),print(o if MODE=='share' and False else round(time.time()-T0),end=' ',flush=True)) for o in p.imap(job,jobs)]
    if MODE=='share': R=pd.DataFrame(R); R['found']=R.d_lo>0; R.to_csv(O+'v_share.csv',index=False); print(); print(R.groupby('share')[['when','age','d','d_lo','found']].mean().round(3).to_string())
    else:
        out=[]
        for h in ('cut','blocks'): o,g=summary([x for a,b,x in R if a==h],np.random.default_rng(0)); o.update(mode=MODE,design=h); out.append(o); g.to_csv(O+f'v_{MODE}_{h}_incidents.csv')
        R=pd.DataFrame(out); R.to_csv(O+f'v_{MODE}.csv',index=False); print(); print(R.round(3).to_string())
