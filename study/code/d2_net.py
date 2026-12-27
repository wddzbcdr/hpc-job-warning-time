"""Exploratory, engineering value: net node-hours of acting on every alert (one checkpoint of the jobs on the alerted node, C minutes on all nodes of the job), for the thresholds that the validation block set at each budget. Benefit: work of protected interrupted jobs up to the alert (no periodic checkpoint), or since the last hourly checkpoint.
usage: d2_net.py SCORES.npz TAG [max budget merged] [max budget alert]"""
import sys,glob,json; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit
q=np.load(sys.argv[1]); key,Q=q['key'],q['P']; TAG=sys.argv[2]; T_=key%T; B_=block[T_]; close=lambda t:(t+t0+1)*900.
O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); O=O[((O.cost=='merged')&(O.budget<=5))|((O.cost=='alert')&(O.budget<=50))]
L=pd.concat([pd.read_parquet(f,columns=['job','node','a','e','nn']) for f in sorted(glob.glob('/tmp/work/jobs_2[12]-*.parquet'))]).drop_duplicates(['job','node','a','e']); L=L[L.node.isin(nodes)&(L.nn>0)]; L['r']=row[L.node.values]; L=L.sort_values(['r','a']); la,le,ln,lr=L.a.values.astype(float),L.e.values.astype(float),L.nn.values.astype(float),L.r.values; rs=np.searchsorted(lr,np.arange(N+1)); print('job rows',len(L))
@njit
def running(r,t,rs,la,le,ln):
    """number of jobs and sum of their node counts on node r at time t (jobs up to 26 h long are seen)"""
    J=np.zeros(len(r)); S=np.zeros(len(r))
    for i in range(len(r)):
        lo,hi=rs[r[i]],rs[r[i]+1]; k=lo+np.searchsorted(la[lo:hi],t[i],'right')-1
        while k>=lo and la[k]>t[i]-93600:
            if le[k]>t[i]: J[i]+=1; S[i]+=ln[k]
            k-=1
    return J,S
@njit
def thin(n,t,S=4):
    k=np.zeros(len(n),np.bool_); ln,q=-1,-1
    for i in range(len(n)):
        if n[i]!=ln: ln=n[i]; q=-1
        if t[i]>=q: k[i]=True; q=t[i]+S
    return k
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); JT={}
for x in FN.itertuples():
    r=row[x.node] if x.node<1000 else -1; j=b.loc[x.i]
    if r>=0: 
        S=j.S if j.S==j.S else j.e
        for t in range(int((S-90*60)//900-t0-1),int((S-15*60)//900-t0+1)):
            if 0<=t<T and 900<=S-close(t)<=5400 and close(t)>j.a: JT.setdefault(r*T+t,[]).append((x.i,j.nraw,close(t)-j.a))
R=[]
for (c,B,s,f),g in O.groupby(['cost','budget','set','fold']):
    th=g.th.iloc[0]; i=np.flatnonzero((B_==f)&(Q[:,'ABC'.index(s)]>th)); k=key[i]; k=k[thin(k//T,k%T)] if len(k) else k; J,S=running(k//T,close(k%T),rs,la,le,ln) if len(k) else (np.zeros(0),np.zeros(0)); u={}
    for x in k.tolist():
        for w in JT.get(x,()): u.setdefault(w[0],w)
    R.append(dict(cost=c,budget=B,set=s,fold=f,alerts=len(k),jobs_ck=J.sum(),nodes_ck=S.sum(),prot=len(u),saved=sum(w[1]*w[2]/3600 for w in u.values()),saved_h=sum(w[1]*(w[2]%3600)/3600 for w in u.values())))
R=pd.DataFrame(R); g=R.groupby(['cost','budget','set'])[['alerts','jobs_ck','nodes_ck','prot','saved','saved_h']].sum()
for C in (1,5,10): g[f'net_C{C}']=g.saved-g.nodes_ck*C/60
g['net_h_C5']=g.saved_h-g.nodes_ck*5/60; g['breakeven_C_min']=g.saved/g.nodes_ck*60; pd.set_option('display.width',220); print(g.round(1).to_string()); R.to_parquet(f'/tmp/work/d2_{TAG}.parquet')
