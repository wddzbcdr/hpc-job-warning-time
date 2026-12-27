"""List of (node, slot) rows whose features are needed for training on loss time and for the job-time signal test. Kinds: 1 = 30 to 90 min before a node loss with a job on the node; 2 = up to 24 h before the last sign of life of the failing node of an interrupted job; 3 = random control windows (5 consecutive alert-capable slots of one node) of blocks 152 to 158, 4,000 per block."""
import sys; sys.path.insert(0,'/tmp/work/code'); from common import *
rng=np.random.default_rng(7); W=[]; close=lambda t:(t+t0+1)*900
def add(n,ref,lo,hi,kind,uid):
    t=np.arange(int((ref-hi*60)//900-t0-1),int((ref-lo*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; d=(ref-close(t))/60; t=t[(d>=lo)&(d<=hi)]; W.append(np.stack([np.full(len(t),n),t,np.full(len(t),kind),np.full(len(t),uid)],1))
L=pd.read_parquet('/tmp/work/s7_losses.parquet').reset_index(drop=True); L=L[L.jobs>0]
for i,n,ref in zip(L.index,L.node,L['last']): add(int(n),ref,30,90,1,i)
F=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i')
for i,n in zip(F.i,F.node):
    j=b.loc[i]; add(int(n),j.S if j.S==j.S else j.e,0,1440,2,i)
for f in range(152,159):
    c=np.flatnonzero(block==f); s=scor[:,c].astype('i1'); ok=s[:,:-4]&s[:,1:-3]&s[:,2:-2]&s[:,3:-1]&s[:,4:]; r,k=np.nonzero(ok); g=rng.choice(len(r),4000,replace=False)
    for u,(a,x) in enumerate(zip(r[g],c[k[g]])): W.append(np.stack([np.full(5,nodes[a]),np.arange(x,x+5),np.full(5,3),np.full(5,f*10000+u)],1))
W=pd.DataFrame(np.concatenate(W),columns=['n','t','kind','uid']); W.to_parquet('/tmp/work/b8_want.parquet'); print(W.groupby('kind').agg(rows=('t','size'),units=('uid','nunique')).to_string())
