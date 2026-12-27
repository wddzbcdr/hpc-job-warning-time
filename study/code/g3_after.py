"""For label events that ended a job and were hit 15 to 90 min before the label: was the node still alive when the alert fired? usage: g3_after.py SCORES.npz TAG"""
import sys; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; close=lambda t:(t+t0+1)*900.
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); jn={}
for x in FN.itertuples():
    if x.node<1000 and row[x.node]>=0 and b.S[x.i]==b.S[x.i]: jn.setdefault(row[x.node],[]).append((b.S[x.i],int(b.inc[x.i])))
@njit
def thin(n,t,S=4):
    k=np.zeros(len(n),np.bool_); ln,q=-1,-1
    for i in range(len(n)):
        if n[i]!=ln: ln=n[i]; q=-1
        if t[i]>=q: k[i]=True; q=t[i]+S
    return k
LJ=[]
for r in jn:
    for k in np.flatnonzero(EV[r]):
        L=(k+t0)*900.; c=[(S,u) for S,u in jn[r] if 0<=L-S<=3600]
        if c: LJ.append((r,L,*max(c)))
O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); Z=[]
for r in O.itertuples():
    ix=np.flatnonzero(B_==r.fold); s=Q[ix,'ABC'.index(r.set)]; k=ix[s>r.th]; k=k[thin(R_[k],T_[k])] if len(k) else k; al={}
    for q in k: al.setdefault(R_[q],[]).append(close(T_[q]))
    for n,L,S,u in LJ:
        for a in al.get(n,()):
            if 900<=L-a<=5400: Z.append((r.cost,r.budget,r.set,u,n,(S-a)/60,(L-a)/60))
Z=pd.DataFrame(Z,columns='cost budget set inc node beforeS beforeL'.split()); g=Z.groupby(['cost','budget','set']).agg(hits=('beforeS','size'),after_loss=('beforeS',lambda s:(s<0).sum()),under15=('beforeS',lambda s:((s>=0)&(s<15)).sum()),useful=('beforeS',lambda s:(s>=15).sum()),incidents=('inc','nunique')); print(TAG); print(g.to_string()); Z.to_parquet(f'/tmp/work/g3_{TAG}.parquet')
