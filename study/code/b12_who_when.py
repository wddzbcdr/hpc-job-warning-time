"""Does the score say WHEN a node will be lost, or only WHICH node is fragile? Same targets as b5_signal.py, three reference sets with the same number of consecutive scorable slots:
all  = random windows of the test block; when = the same node at other times of the block (more than 24 h away from the target); who = other nodes in the same slots.
usage: b12_who_when.py SCORES.npz [tag]"""
import sys, json; sys.path.insert(0,'/tmp/work/code'); from common import *
q=np.load(sys.argv[1]); key,Q=q['key'],q['P']; tag=sys.argv[2] if len(sys.argv)>2 else 'seed0'; rng=np.random.default_rng(0); r_,t_=key//T,key%T; b_=block[t_]; X,H=15,90; close=lambda t:(t+t0+1)*900
rs=np.searchsorted(r_,np.arange(N+1)); order=np.argsort(b_,kind='stable'); first=np.searchsorted(b_[order],FOLDS); cnt=np.array([(b_==f).sum() for f in FOLDS])
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet')
def windows(L):
    W=[]
    for r,ref,a,u,c in L:
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60)&(close(t)>a); k=int(r)*T+t[m]; j=np.searchsorted(key,k); g=j<len(key); j,k=j[g],k[g]; j=j[key[j]==k]; j=j[b_[j]>=153] if len(j) else j
        if len(j): W.append((u,c,j))
    return W
job=[]
for x in FN.itertuples():
    r=row[x.node] if x.node<1000 else -1; j=b.loc[x.i]
    if r>=0 and j.period=='test period': job.append((r,j.S if j.S==j.S else j.e,j.a,x.i,j.inc))
ev=[(r,(k+t0)*900,-1,i,k) for i,(r,k) in enumerate(zip(P.r,P.k))]
def pr(m,s): return np.nan if len(m)<20 else float((m<s).mean()+.5*(m==s).mean())
def roll(k,n,col):
    """best score of the n consecutive slots starting at positions k, only where they are consecutive slots of one node"""
    k=k[k+n<=len(key)]; e=k+n-1; ok=(r_[e]==r_[k])&(t_[e]-t_[k]==n-1); k=k[ok]; return np.max(Q[k[:,None]+np.arange(n)][:,:,col],1) if len(k) else np.zeros(0)
rowpos={}
def run(W,col):
    out=[]
    for u,c,j in W:
        n=len(j); s=np.max(Q[j,col]); f=b_[j[0]]; i=f-153; r=r_[j[0]]; a=roll(order[first[i]+rng.integers(0,cnt[i]-n,1500)],n,col)
        k=np.arange(rs[r],rs[r+1]); k=k[(b_[k]==f)&(np.abs(t_[k]-t_[j[0]])>96)]; k=k if len(k)<=1500 else rng.choice(k,1500,replace=False); w=roll(k,n,col)
        o=np.arange(N); o=o[o!=r]; kk=np.minimum(np.searchsorted(key,o*T+t_[j[0]]),len(key)-1); kk=kk[key[kk]==o*T+t_[j[0]]]; h=roll(kk,n,col); out.append((u,c,pr(a,s),pr(w,s),pr(h,s)))
    return pd.DataFrame(out,columns=['u','inc','all','when','who'])
res=[]
for nm,L in (('S: interrupted jobs',job),('L: label events',ev)):
    W=windows(L)
    if len(W)>2500: W=[W[i] for i in rng.permutation(len(W))[:2500]]
    for i,s in enumerate('ABC'):
        a=run(W,i); g=a.groupby('inc')[['all','when','who']].mean(); d=dict(target=nm,set=s,units=len(a),incidents=len(g))
        for c in ('all','when','who'):
            v=g[c].dropna().values; bt=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(2000)]; d[c]=f'{v.mean():.3f} ({np.quantile(bt,.025):.3f}-{np.quantile(bt,.975):.3f})'
        res.append(d)
res=pd.DataFrame(res); pd.set_option('display.width',220); print(tag); print(res.to_string()); res.to_json(f'/tmp/work/b12_{tag}.json')
