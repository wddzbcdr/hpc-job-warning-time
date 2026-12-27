"""Jobs that run on the node at each exported Marconi100 alert (jobs up to 30 h long). usage: x3_m100_jobs_at.py TAG"""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit
L=pd.concat([pd.read_parquet(f,columns=['job','node','a','e','nn']) for f in sorted(glob.glob('/tmp/work/jobs_2[0-2]-*.parquet'))]).drop_duplicates(['job','node','a','e']); L=L[L.node.isin(nodes)&(L.nn>0)&(L.e>L.a)]; L['r']=row[L.node.values]; L['j']=pd.factorize(pd.MultiIndex.from_arrays([L.job,L.a]))[0]; L=L.sort_values(['r','a']); la,le,ln,lr,lj=L.a.values.astype(float),L.e.values.astype(float),L.nn.values.astype(float),L.r.values,L.j.values; rs=np.searchsorted(lr,np.arange(N+1))
@njit
def at(r,t,rs,la,le):
    I=[];K=[]
    for i in range(len(r)):
        lo,hi=rs[r[i]],rs[r[i]+1]; k=lo+np.searchsorted(la[lo:hi],t[i],'right')-1
        while k>=lo and la[k]>t[i]-108000:
            if le[k]>t[i]: I.append(i);K.append(k)
            k-=1
    return np.array(I),np.array(K)
for TAG in sys.argv[1:]:
    A=pd.read_parquet(f'/tmp/work/x1_alerts_{TAG}.parquet').reset_index(drop=True); A['aid']=np.arange(len(A)); U=A[['unit','t']].drop_duplicates().reset_index(drop=True); i,k=at(U.unit.values,U.t.values.astype(float),rs,la,le); q=pd.DataFrame(dict(unit=U.unit.values[i],t=U.t.values[i],job=lj[k],nodes=ln[k])); q.to_parquet(f'/tmp/work/x3_jobs_{TAG}.parquet'); print(TAG,'alerts',len(A),'distinct',len(U),'with a job',round(len(np.unique(i))/len(U),3),'pairs',len(q))
h=(L.e-L.a); J=L.drop_duplicates('j')[['a','e','nn']].rename(columns={'nn':'nodes'}); J.to_parquet('/tmp/work/x3_jobs_all.parquet'); print('jobs',len(J))
