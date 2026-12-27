"""Which part of the evaluation standard changes the answer, the clock or the population? The same alerts (thresholds from the validation block, equal budgets) are scored four ways:
  LL label events, label clock;  LJ label events that ended a job, label clock;  SL confirmed physical losses of any node, loss clock;  SJ interrupted jobs, loss clock (alert while the job runs).
Window 15 to 90 min before the clock in every cell. Chance = the same number of alerts on random slots. Also AUROC of the best score in the window against random windows.
usage: g1_two_by_two.py SCORES.npz TAG"""
import sys; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; X,H=15,90; rng=np.random.default_rng(0)
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)]
SJ=[(row[x.node],(b.S[x.i] if b.S[x.i]==b.S[x.i] else b.e[x.i]),b.a[x.i],int(b.inc[x.i])) for x in FN.itertuples() if x.node<1000 and row[x.node]>=0]
ev=[(r,k) for r in range(N) for k in np.flatnonzero(EV[r])]; LL=[(r,(k+t0)*900.,-1,k) for r,k in ev]
jn={}
for r,S,a,u in SJ: jn.setdefault(r,[]).append(S)
LJ=[(r,L,-1,k) for r,L,_,k in LL if any(0<=L-S<=3600 for S in jn.get(r,()))]
SL=[(row[int(x.node)],x.last,-1,int(x.last//1800)) for x in l.itertuples()]; SI=[(row[int(x.node)],x.last,-1,int(x.last//1800)) for x in l[l.isolated].itertuples()]
CELL=dict(LL=LL,LJ=LJ,SL=SL,SI=SI,SJ=SJ); close=lambda t:(t+t0+1)*900
def slots(C):
    out={}
    for u,(r,ref,a,c) in enumerate(C):
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=X*60)&(ref-close(t)<=H*60)&(close(t)>a); k=r*T+t[m]; j=np.searchsorted(key,k); g=(j<len(key)); j=j[g][key[j[g]]==k[g]]
        if len(j): out[u]=(j,c)
    return out
SLO={c:slots(v) for c,v in CELL.items()}; W={c:np.zeros(len(key),bool) for c in CELL}
@njit
def thin(n,t,S=4):
    k=np.zeros(len(n),np.bool_); ln,q=-1,-1
    for i in range(len(n)):
        if n[i]!=ln: ln=n[i]; q=-1
        if t[i]>=q: k[i]=True; q=t[i]+S
    return k
O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); OUT=[]; f_of={c:{u:B_[j[0]] for u,(j,_) in s.items()} for c,s in SLO.items()}
for r in O[['fold','set','cost','budget','th']].itertuples():
    ix=np.flatnonzero(B_==r.fold); i='ABC'.index(r.set); s=Q[ix,i]; k=ix[s>r.th]; k=k[thin(R_[k],T_[k])] if len(k) else k; hit=np.zeros(len(key),bool); hit[k]=True; rec=dict(fold=r.fold,set=r.set,cost=r.cost,budget=r.budget,alerts=len(k))
    for c,S_ in SLO.items():
        us=[(j,g) for u,(j,g) in S_.items() if f_of[c][u]==r.fold]; h=[g for j,g in us if hit[j].any()]; rec[c]=len(h); rec[c+'_n']=len(us); rec[c+'_times']=len(set(h)); rec[c+'_E']=float((1-np.exp(len(k)*np.log1p(-np.array([len(j) for j,_ in us])/len(ix)))).sum()) if len(us) else 0.
    OUT.append(rec)
D=pd.DataFrame(OUT); D.to_parquet(f'/tmp/work/g1_{TAG}.parquet'); cs=list(CELL); g=D.groupby(['cost','budget','set'])[[x for c in cs for x in (c,c+'_E',c+'_times')]].sum(); n=D[(D.cost=='merged')&(D.budget==1)&(D.set=='A')][[c+'_n' for c in cs]].sum(); print('targets with a scorable slot in the window',n.to_dict())
g=g.reset_index(); g=g[g.budget.isin([.5,1,2,5,10])]; print(g.round(1).to_string(index=False))
print(D.groupby('set')[[c for c in cs]].sum())
order=np.argsort(B_,kind='stable'); first=np.searchsorted(B_[order],FOLDS); cnt=np.array([(B_==f).sum() for f in FOLDS]); A=[]
for c in cs:
    S_=[(u,j,g) for u,(j,g) in SLO[c].items() if f_of[c][u]>=153]
    if len(S_)>2500: S_=[S_[i] for i in rng.choice(len(S_),2500,replace=False)]
    for m,s in enumerate('ABC'):
        z=[]
        for u,j,g in S_:
            f=B_[j[0]]-153; nn=len(j); st=order[first[f]+rng.integers(0,cnt[f]-nn,600)]; w=np.minimum(st[:,None]+np.arange(nn),len(key)-1); ok=(R_[w[:,-1]]==R_[w[:,0]])&(T_[w[:,-1]]-T_[w[:,0]]==nn-1); mx=Q[w[ok]][:,:,m].max(1); v=np.nanmax(Q[j,m]); z.append((g,(mx<v).mean()+.5*(mx==v).mean()))
        z=pd.DataFrame(z,columns=['g','auc']).groupby('g').auc.mean().values; bt=[z[rng.integers(0,len(z),len(z))].mean() for _ in range(1000)]; A.append((c,s,len(S_),len(z),z.mean(),*np.quantile(bt,[.025,.975])))
A=pd.DataFrame(A,columns='cell set targets groups auc lo hi'.split()); print(A.round(3).to_string(index=False)); A.to_parquet(f'/tmp/work/g1_auc_{TAG}.parquet')
