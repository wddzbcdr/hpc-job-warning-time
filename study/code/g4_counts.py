"""How many targets does each evaluation standard have per four-month block? Units with at least one scorable slot 15 to 90 min before the clock."""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *
q_=np.load('/tmp/work/b4_seed0.npz'); key=q_['key']; B_=block[key%T]; X,H=15,90; close=lambda t:(t+t0+1)*900.
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)].sort_values('last'); l['inc']=(l['last'].diff().fillna(1e9)>1800).cumsum()
def cnt(C,run=False):
    o={}
    for r,ref,a,g in C:
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60)&(close(t)>a); k=r*T+t[m]; j=np.searchsorted(key,k); q=j<len(key); j=j[q][key[j[q]]==k[q]]
        if len(j): x=o.setdefault(int(B_[j[0]]),[0,set()]); x[0]+=1; x[1].add(g)
    return {k:(v[0],len(v[1])) for k,v in sorted(o.items())}
ev=[(r,(k+t0)*900.,-1,int(k)) for r in range(N) for k in np.flatnonzero(EV[r])]; R={}
R['label events (slots)']=cnt(ev); mk=lambda x:[(row[int(q.node)],q.last,-1,q.inc) for q in x.itertuples()]
R['losses, all']=cnt(mk(l)); R['losses, isolated']=cnt(mk(l[l.isolated])); R['losses, job on node']=cnt(mk(l[l.jobs>0])); R['losses, isolated, job on node']=cnt(mk(l[l.isolated&(l.jobs>0)])); R['losses, NODE_FAIL']=cnt(mk(l[l.nf>0]))
R['interrupted jobs, running']=cnt([(row[x.node],(b.S[x.i] if b.S[x.i]==b.S[x.i] else b.e[x.i]),b.a[x.i],int(b.inc[x.i])) for x in FN.itertuples() if x.node<1000 and row[x.node]>=0])
print(pd.DataFrame(R).T.reindex(columns=range(150,159)).to_string())
