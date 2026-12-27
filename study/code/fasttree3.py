"""Block-wise evaluation of HistGradientBoosting trees with at most 16 leaves (QuickScorer idea: every node that sends a row to the right clears the leaves of its left subtree).
Same numbers as decision_function; numerical features only."""
import numpy as np
from numba import njit, prange
LUT=np.zeros(65536,'u1')
for i in range(16): LUT[np.arange(1<<i,65536,1<<(i+1))]=i
def down(t):
    f=t.astype('f4'); up=f.astype('f8')>t; f[up]=np.nextafter(f[up],np.float32(-np.inf)); return f
def flatten(m):
    F,T,M,ML,TR,V=[],[],[],[],[],[]
    for k,it in enumerate(m._predictors):
        n=it[0].nodes; val=np.zeros(16); cnt=0; leaves={}
        def walk(i):
            nonlocal cnt
            if n['is_leaf'][i]: val[cnt]=n['value'][i]; cnt+=1; return 1<<(cnt-1)
            l=walk(n['left'][i]); r=walk(n['right'][i]); F.append(n['feature_idx'][i]); T.append(n['num_threshold'][i]); M.append(~l); ML.append(n['missing_go_to_left'][i]); TR.append(k); return l|r
        walk(0); assert cnt<=16; V.append(val)
    F,T,M,ML,TR=np.array(F,'i4'),down(np.array(T,'f8')),np.array(M,'i4'),np.array(ML,'u1'),np.array(TR,'i4'); o=np.lexsort((T,F)); return F[o],T[o],M[o],ML[o],TR[o],np.array(V),float(np.ravel(m._baseline_prediction)[0])
B=32
@njit(parallel=True,cache=True)
def _run(X,cols,F,T,M,ML,TR,V,base,LUT):
    n=X.shape[0]; K=V.shape[0]; out=np.empty(n,'f4'); nb=(n+B-1)//B; Q=len(cols)
    for b in prange(nb):
        lo=b*B; hi=min(lo+B,n); x=np.empty((Q,B),np.float32); v=np.full((K,B),np.int32(-1),np.int32)
        for q in range(Q):
            for i in range(B): x[q,i]=X[min(lo+i,n-1),cols[q]]
        for j in range(len(F)):
            a=x[F[j]]; w=v[TR[j]]; m=M[j]; t=T[j]
            if ML[j]:
                for i in range(B): w[i]=w[i]&(m|-np.int32(not (a[i]>t)))
            else:
                for i in range(B): w[i]=w[i]&(m|-np.int32(a[i]<=t))
        s=np.full(B,base)
        for k in range(K):
            for i in range(B): s[i]+=V[k,LUT[v[k,i]&0xFFFF]]
        for i in range(hi-lo): out[lo+i]=s[i]
    return out
def score(flat,X,cols): return _run(X,np.asarray(cols,'i4'),*flat,LUT)
if __name__=='__main__':
    from sklearn.ensemble import HistGradientBoostingClassifier as H; import time, sys; from numba import set_num_threads; set_num_threads(1)
    r=np.random.default_rng(0); X=r.normal(size=(300000,40)).astype('f4'); X[:,3]=np.round(X[:,3],1); X[r.random(X.shape)<.02]=np.nan; y=(np.nan_to_num(X[:,3])+np.nan_to_num(X[:,7])*np.nan_to_num(X[:,1])+r.normal(size=len(X))>1.5); c=[1,3,7,9,20]; m=H(learning_rate=.05,max_iter=200,max_leaf_nodes=15,min_samples_leaf=50,early_stopping=False).fit(X[:60000][:,c],y[:60000]); f=flatten(m); score(f,X[:100],c)
    t=time.time(); a=m.decision_function(X[:,c]).astype('f4'); t1=time.time(); b=score(f,X,c); t2=time.time(); print('largest difference',np.abs(a-b).max(),'sklearn s',round(t1-t,2),'fast s (one thread)',round(t2-t1,2),'microseconds per row',round((t2-t1)/len(X)*1e6,2))
