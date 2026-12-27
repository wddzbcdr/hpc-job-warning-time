"""Is the advantage on empty nodes only 'empty nodes score higher'? AUROC of the best score 15 to 90 min before the last sign of life against random windows of the same block whose node was in the same state (job / no job) at the end of the window.
usage: g10_state_matched.py SCORES.npz TAG"""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; X,H=15,90; rng=np.random.default_rng(0); close=lambda t:(t+t0+1)*900
J=pd.concat([pd.read_parquet(f,columns=['node','a','e']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(); J=J[(J.node<1000)&(J.node>=0)]; J=J[row[J.node.astype(int)]>=0]
D=np.zeros((N,T+1),'i4'); r=row[J.node.astype(int)]; a=np.clip(np.ceil(J.a.values/900).astype(int)-t0-1,0,T); e=np.clip((J.e.values//900).astype(int)-t0-1,0,T); ok=e>a; np.add.at(D,(r[ok],a[ok]),1); np.add.at(D,(r[ok],e[ok]),-1); BUSY=(np.cumsum(D,1)[:,:T]>0)  # job running at the close of the slot
bz=BUSY[R_,T_]; print('share of scored slots with a job',round(bz.mean(),3))
l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)&l.isolated].rename(columns={'last':'S'})
order=np.argsort(B_,kind='stable'); first=np.searchsorted(B_[order],FOLDS); cnt=np.array([(B_==f).sum() for f in FOLDS]); A=[]
for c,L in (('job on the node',l[l.jobs>0]),('node empty',l[l.jobs==0])):
    S_=[]
    for q in L.itertuples():
        r,ref,g=row[int(q.node)],q.S,int(q.S//1800); t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60); k=r*T+t[m]; j=np.searchsorted(key,k); z=j<len(key); j=j[z][key[j[z]]==k[z]]
        if len(j) and B_[j[0]]>=153: S_.append((j,g))
    for ref_ in ('any window','same state'):
        for m,s in enumerate('ABC'):
            z=[]
            for j,g in S_:
                f=B_[j[0]]-153; nn=len(j); st=order[first[f]+rng.integers(0,cnt[f]-nn,4000 if ref_=='same state' else 600)]; w=np.minimum(st[:,None]+np.arange(nn),len(key)-1); ok=(R_[w[:,-1]]==R_[w[:,0]])&(T_[w[:,-1]]-T_[w[:,0]]==nn-1)
                if ref_=='same state': ok&=bz[w[:,-1]]==bool(bz[j[-1]])
                w=w[ok][:600]; mx=Q[w][:,:,m].max(1); v=np.nanmax(Q[j,m]); z.append((g,(mx<v).mean()+.5*(mx==v).mean()))
            z=pd.DataFrame(z,columns=['g','auc']).groupby('g').auc.mean().values; bt=[z[rng.integers(0,len(z),len(z))].mean() for _ in range(1000)]; A.append((c,ref_,s,len(S_),len(z),z.mean(),*np.quantile(bt,[.025,.975])))
A=pd.DataFrame(A,columns='cell reference set losses groups auc lo hi'.split()); print(TAG); print(A.round(3).to_string(index=False)); A.to_parquet(f'/tmp/work/g10_{TAG}.parquet')
