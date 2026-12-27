"""Why are losses of empty nodes easier to score? For isolated physical losses in the test blocks: was the node already drained by the operators, marked bad, or without a job for hours, before the last sign of life?
Control: random (node, time) pairs of the same test block, node observed, not marked bad, matched on job / no job."""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *
rng=np.random.default_rng(0); DR=np.unpackbits(np.load('/tmp/work/raw_drain.npy'),axis=1)[:,:T].astype(bool); ST=np.load('/tmp/work/raw_state.npy')
l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)&l.isolated].copy(); l['k']=(l['last']//900-t0).astype(int); l=l[(l.k>8)&(l.k<T)]; l=l[block[l.k]>=153]
J=pd.concat([pd.read_parquet(f,columns=['node','a','e']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(); J=J[(J.node<1000)&(J.node>=0)]; JN={n:(x.a.values[o:=np.argsort(x.a.values)],x.e.values[o]) for n,x in J.groupby('node')}
def jobstate(n,t):
    if n not in JN: return False,np.nan
    a,e=JN[n]; k=np.searchsorted(a,t,'right'); w=e[max(0,k-400):k]
    if not len(w): return False,np.nan
    return bool((w>t).any()),max(0.,(t-w.max())/3600)
def look(n,k,t):
    s=slice(max(0,k-96),k); return dict(drain15=DR[n,k-1],drain90=DR[n,k-6],drain24=DR[n,s].any(),bad15=ST[n,k-1]>0,bad24=(ST[n,s]>0).any(),idle_h=jobstate(n,t-900)[1],busy15=jobstate(n,t-900)[0])
A=pd.DataFrame([dict(cell='loss, job' if x.jobs>0 else 'loss, empty',g=int(x.last_//1800),**look(int(x.node),x.k,x.last_)) for x in l.rename(columns={'last':'last_'}).itertuples()])
C=[]; ok=np.flatnonzero(block>=153)
while len(C)<20000:
    n=int(nodes[rng.integers(N)]); k=int(rng.choice(ok))
    if k<100 or ST[n,k]!=0: continue
    t=(k+t0)*900.+rng.uniform(0,900); d=look(n,k,t); C.append(dict(cell='control, job' if jobstate(n,t)[0] else 'control, empty',g=len(C),**d))
A=pd.concat([A,pd.DataFrame(C)]); A['idle1']=A.idle_h>1; A['idle6']=A.idle_h>6; A['idle24']=A.idle_h>24
print(A.groupby('cell').agg(n=('g','size'),groups=('g','nunique'),drain15=('drain15','mean'),drain90=('drain90','mean'),drain24=('drain24','mean'),bad15=('bad15','mean'),bad24=('bad24','mean'),idle1=('idle1','mean'),idle6=('idle6','mean'),idle24=('idle24','mean'),med_idle=('idle_h','median')).round(3).to_string()); A.to_parquet('/tmp/work/g8_drained.parquet')
