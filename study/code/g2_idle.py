"""Are the predictable failures the ones on empty nodes? AUROC of the best score 15 to 90 min before the clock, split by whether a job was on the node.
Loss clock: isolated physical losses with and without a job at the last sign of life. Label clock: label events with and without a job on the node 30 min before the label.
usage: g2_idle.py SCORES.npz TAG"""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; X,H=15,90; rng=np.random.default_rng(0); close=lambda t:(t+t0+1)*900
l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)]
J=pd.concat([pd.read_parquet(f,columns=['node','a','e']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(); J=J[(J.node<1000)&(J.node>=0)]; JN={n:(x.a.values[o:=np.argsort(x.a.values)],x.e.values[o]) for n,x in J.groupby('node')}
def busy(n,t):
    if n not in JN: return False
    a,e=JN[n]; k=np.searchsorted(a,t,'right'); return bool((e[max(0,k-300):k]>t).any())
ev=[(r,k) for r in range(N) for k in np.flatnonzero(EV[r])]; lb=np.array([busy(int(nodes[r]),(k+t0)*900.-1800) for r,k in ev]); print('label events',len(ev),'with a job 30 min before',int(lb.sum()))
iso=l[l.isolated]; mk=lambda x:[(row[int(q.node)],q.last,int(q.last//1800)) for q in x.itertuples()]
CELL={'loss, job on the node':mk(iso[iso.jobs>0]),'loss, node empty':mk(iso[iso.jobs==0]),'loss, NODE_FAIL job':mk(iso[iso.nf>0]),'label, job on the node':[(r,(k+t0)*900.,k) for (r,k),z in zip(ev,lb) if z],'label, node empty':[(r,(k+t0)*900.,k) for (r,k),z in zip(ev,lb) if not z]}
order=np.argsort(B_,kind='stable'); first=np.searchsorted(B_[order],FOLDS); cnt=np.array([(B_==f).sum() for f in FOLDS]); A=[]; PER=[]
for c,C in CELL.items():
    S_=[]
    for r,ref,g in C:
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60); k=r*T+t[m]; j=np.searchsorted(key,k); q=j<len(key); j=j[q][key[j[q]]==k[q]]
        if len(j) and B_[j[0]]>=153: S_.append((j,g))
    if len(S_)>3000: S_=[S_[i] for i in rng.choice(len(S_),3000,replace=False)]
    for m,s in enumerate('ABC'):
        z=[]
        for j,g in S_:
            f=B_[j[0]]-153; nn=len(j); st=order[first[f]+rng.integers(0,cnt[f]-nn,600)]; w=np.minimum(st[:,None]+np.arange(nn),len(key)-1); ok=(R_[w[:,-1]]==R_[w[:,0]])&(T_[w[:,-1]]-T_[w[:,0]]==nn-1); mx=Q[w[ok]][:,:,m].max(1); v=np.nanmax(Q[j,m]); z.append((g,(mx<v).mean()+.5*(mx==v).mean()))
        z=pd.DataFrame(z,columns=['g','auc']).groupby('g').auc.mean().values; bt=[z[rng.integers(0,len(z),len(z))].mean() for _ in range(1000)]; A.append((c,s,len(S_),len(z),z.mean(),*np.quantile(bt,[.025,.975]),(z>.99).mean()))
A=pd.DataFrame(A,columns='cell set targets groups auc lo hi top1'.split()); print(TAG); print(A.round(3).to_string(index=False)); A.to_parquet(f'/tmp/work/g2_{TAG}.parquet')
