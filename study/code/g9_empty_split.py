"""The empty-node losses that the models could score, split: node already drained or marked bad at S-15 min, or not. AUROC as in g2_idle.py (best score 15 to 90 min before the last sign of life against random windows of the same block).
Also label events: was the node drained at the label or in the 90 min before it? usage: g9_empty_split.py SCORES.npz TAG"""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; X,H=15,90; rng=np.random.default_rng(0); close=lambda t:(t+t0+1)*900
DR=np.unpackbits(np.load('/tmp/work/raw_drain.npy'),axis=1)[:,:T].astype(bool); ST=np.load('/tmp/work/raw_state.npy')
l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)&l.isolated].rename(columns={'last':'S'}); l['k']=(l.S//900-t0).astype(int); l=l[(l.k>8)&(l.k<T)]
l['known']=[bool(DR[int(n),k-1] or ST[int(n),k-1]>0) for n,k in zip(l.node,l.k)]
mk=lambda x:[(row[int(q.node)],q.S,int(q.S//1800)) for q in x.itertuples()]
CELL={'job on the node':mk(l[l.jobs>0]),'empty, all':mk(l[l.jobs==0]),'empty, already drained or marked bad':mk(l[(l.jobs==0)&l.known]),'empty, not known':mk(l[(l.jobs==0)&~l.known])}
order=np.argsort(B_,kind='stable'); first=np.searchsorted(B_[order],FOLDS); cnt=np.array([(B_==f).sum() for f in FOLDS]); A=[]
for c,C in CELL.items():
    S_=[]
    for r,ref,g in C:
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60); k=r*T+t[m]; j=np.searchsorted(key,k); q=j<len(key); j=j[q][key[j[q]]==k[q]]
        if len(j) and B_[j[0]]>=153: S_.append((j,g))
    for m,s in enumerate('ABC'):
        z=[]
        for j,g in S_:
            f=B_[j[0]]-153; nn=len(j); st=order[first[f]+rng.integers(0,cnt[f]-nn,600)]; w=np.minimum(st[:,None]+np.arange(nn),len(key)-1); ok=(R_[w[:,-1]]==R_[w[:,0]])&(T_[w[:,-1]]-T_[w[:,0]]==nn-1); mx=Q[w[ok]][:,:,m].max(1); v=np.nanmax(Q[j,m]); z.append((g,(mx<v).mean()+.5*(mx==v).mean()))
        z=pd.DataFrame(z,columns=['g','auc']).groupby('g').auc.mean().values; bt=[z[rng.integers(0,len(z),len(z))].mean() for _ in range(1000)]; A.append((c,s,len(S_),len(z),z.mean(),*np.quantile(bt,[.025,.975])))
A=pd.DataFrame(A,columns='cell set losses groups auc lo hi'.split()); print(TAG); print(A.round(3).to_string(index=False)); A.to_parquet(f'/tmp/work/g9_{TAG}.parquet')
ev=[(r,k) for r in range(N) for k in np.flatnonzero(EV[r]) if block[k]>=153]; d=np.array([[DR[nodes[r],k],DR[nodes[r],max(0,k-6):k].any(),DR[nodes[r],k:k+4].any()] for r,k in ev]); sh=shared[[k for r,k in ev]]; print('label events in test blocks',len(ev),'drained at the label',d[:,0].mean().round(3),'in the 90 min before',d[:,1].mean().round(3),'within 1 h after',d[:,2].mean().round(3),'| shared',d[sh,0].mean().round(3),'isolated',d[~sh,0].mean().round(3))
