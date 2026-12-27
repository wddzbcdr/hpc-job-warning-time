"""Addendum B, step B2. Is there a signal at job time? For every reachable interrupted job: best score of the failing node 15 to 90 min before clock S (last sign of life), against random windows of the same test block with the same number of scorable slots. The same for the start of the label event (clock L).
usage: b5_signal.py SCORES.npz [tag]"""
import sys, json; sys.path.insert(0,'/tmp/work/code'); from common import *
q=np.load(sys.argv[1]); key,Q=q['key'],q['P']; tag=sys.argv[2] if len(sys.argv)>2 else 'seed0'; rng=np.random.default_rng(0); r_,t_=key//T,key%T; b_=block[t_]; X,H=15,90; close=lambda t:(t+t0+1)*900
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet')
def windows(L):
    """L: (row, reference second, start second, unit, incident); returns positions in key of the scorable slots of each window"""
    W=[]
    for r,ref,a,u,c in L:
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60)&(close(t)>a); t=t[m]; k=int(r)*T+t; j=np.searchsorted(key,k); j=j[(j<len(key))]; j=j[np.isin(key[j],k)] if len(j) else j
        j=j[b_[j]>=153] if len(j) else j
        if len(j): W.append((u,c,j))
    return W
job=[]
for x in FN.itertuples():
    r=row[x.node] if x.node<1000 else -1; j=b.loc[x.i]
    if r>=0 and j.period=='test period': job.append((r,j.S if j.S==j.S else j.e,j.a,x.i,j.inc))
ev=[(r,(k+t0)*900,-1,i,k) for i,(r,k) in enumerate(zip(P.r,P.k))]
first=np.searchsorted(b_[np.argsort(b_,kind='stable')],FOLDS); order=np.argsort(b_,kind='stable'); cnt=np.array([(b_==f).sum() for f in FOLDS])
def auc(W,col):
    """share of 2,000 random windows (same block, same number of consecutive scorable slots on one node) whose best score is lower"""
    out=[]
    for u,c,j in W:
        f=b_[j[0]]; n=len(j); s=np.nanmax(Q[j,col]); i=f-153; k=order[first[i]+rng.integers(0,cnt[i]-n,2000)]; w=np.minimum(k[:,None]+np.arange(n),len(key)-1); ok=(r_[w[:,-1]]==r_[w[:,0]])&(t_[w[:,-1]]-t_[w[:,0]]==n-1); m=np.max(Q[w[ok]][:,:,col],1); out.append((u,c,((m<s).mean()+.5*(m==s).mean())))
    return pd.DataFrame(out,columns=['u','inc','auc'])
res={}
for nm,L in (('S, interrupted jobs',job),('L, label events',ev)):
    W=windows(L)
    for i,s in enumerate('ABC'):
        a=auc(W,i); g=a.groupby('inc').auc.mean(); v=g.values; bt=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]; res[nm+' '+s]=dict(units=len(a),incidents=len(g),auc=round(v.mean(),3),lo=round(np.quantile(bt,.025),3),hi=round(np.quantile(bt,.975),3),per_unit=round(a.auc.mean(),3),top1pct=round((g>.99).mean(),3))
print(tag); print(pd.DataFrame(res).T.to_string()); json.dump(res,open(f'/tmp/work/b5_{tag}.json','w'))
