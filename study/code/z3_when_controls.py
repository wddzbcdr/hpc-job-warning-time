"""Addendum V, step 3 (Stampede): can the procedure find a time signal when there is one?
real    = the normal end of completed jobs instead of the loss, same number of cases (233 to train, 65 to test), 20 draws
planted = CPU use lowered by delta of the pair's own standard deviations (plus the floor) in the last 90 minutes before the loss, in a share of the incidents, 10 draws each
usage: z3_when_controls.py real|planted   (four processes)"""
import sys, time, os; os.environ['OMP_NUM_THREADS']='1'; import numpy as np, pandas as pd; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *; from multiprocessing import Pool
O='/tmp/work/when/'; MODE=sys.argv[1]; T0=time.time(); FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.])
A=pd.read_parquet(O+'pairs.parquet'); W=pd.read_parquet(O+'rows.parquet'); m=A.set_index('pid'); W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); W['id']=m.id.reindex(W.pid).values
z=np.load(O+'series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]; U=W[W.kind.str.startswith('end' if MODE=='real' else 'loss')].reset_index(drop=True)
# keep only the segments that are needed
seg=np.unique(np.searchsorted(st,U.row.values,'right')-1); n=en[seg]-st[seg]; new=np.r_[0,np.cumsum(n)]; idx=np.concatenate([np.arange(a,b) for a,b in zip(st[seg],en[seg])]); X,t=X[idx],t[idx]; U['row']=new[np.searchsorted(st[seg],U.row.values,'right')-1]+U.row.values-st[seg][np.searchsorted(st[seg],U.row.values,'right')-1]; st,en=new[:-1],new[1:]; F=changes(X,t,st,en,FLOOR,LAG,FAR); print(MODE,'rows',len(U),'segments',len(st),round(time.time()-T0),flush=True)
def one(F,U,seed,rng):
    V=weights(U[U.part<12],A,seed); M=tree(F,V,seed); E=U[U.part>=12]; L=compare(when(E,M.predict_proba(F[E.row.values])[:,1]),A); return summary([L],rng)[0]
if MODE=='real':
    c=U[U.kind=='end'].drop_duplicates('id'); tr,te=[c.id[(c.part<12)==k].values for k in (True,False)]; print('usable cases',len(tr),len(te),flush=True)
    def job(d):
        ids=np.r_[tr[d*233:(d+1)*233],te[d*65:(d+1)*65]]; o=one(F,U[U.id.isin(ids)],d%3,np.random.default_rng(d)); o.update(draw=d); return o
    jobs=[d for d in range(20) if (d+1)*233<=len(tr) and (d+1)*65<=len(te)]
else:
    cases=A[A.kind=='loss']; cases=cases[cases.pid.isin(U.pid)]; code=dict(zip(key[seg].tolist(),range(len(seg)))); where=np.array([code[k] for k in (cases.unit.values.astype('i8')*10**9+cases.job.values).tolist()]); incs=cases.inc.unique()
    def job(a):
        delta,phi,d=a; g=np.random.default_rng(int(1000*delta+100*phi)*100+d); hit=set(g.permutation(incs)[:int(round(phi*len(incs)))].tolist()); Z=F.copy(); 
        for q,S,i in zip(where,cases.S.values,cases.inc.values):
            if i in hit:
                s,e=st[q],en[q]; x=X[s:e].copy(); tt=t[s:e]; late=(tt>S-H1*60)&(tt<=S); old=x[tt<=S-H1*60,0]; sd=np.nanstd(old) if np.isfinite(old).sum()>=3 else 0.; x[late,0]-=delta*(sd+FLOOR[0]); Z[s:e]=changes(x,tt,np.array([0]),np.array([e-s]),FLOOR,LAG,FAR)
        o=one(Z,U,d%3,g); o.update(delta=delta,share=phi,draw=d); return o
    jobs=[(x,p,d) for p in (.25,.5,1.) for x in (.5,1.,2.,3.) for d in range(10)]
if __name__=='__main__':
    with Pool(4) as p: R=[]; [ (R.append(o), print({k:(round(float(v),3)) for k,v in o.items()},round(time.time()-T0),flush=True)) for o in p.imap(job,jobs) ]
    R=pd.DataFrame(R); R['found']=R.d_lo>0; R.to_csv(O+f'v_{MODE}.csv',index=False)
    print(R.groupby(['share','delta'] if MODE!='real' else ['cases'])[['when','age','d','d_lo','found']].mean().round(3).to_string()); print('found',int(R.found.sum()),'of',len(R))
