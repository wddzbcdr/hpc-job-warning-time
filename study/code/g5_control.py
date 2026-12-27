"""Addendum G, positive control. Synthetic warnings with known recall r, lead d and precision p are laid on the real timeline and compete with the three released models. Which evaluation standard picks the useful one?
usage: g5_control.py SCORES.npz TAG REALISATIONS   (writes /tmp/work/g5_<TAG>_{real,syn}.parquet)"""
import sys, glob; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit; from multiprocessing import Pool
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; NR=int(sys.argv[3]); R_,T_=key//T,key%T; B_=block[T_]; close=lambda t:(np.asarray(t)+t0+1)*900.; BL=list(range(152,159)); BU=(.5,1.,2.,5.)
first=np.searchsorted(B_[np.argsort(B_,kind='stable')],BL); order=np.argsort(B_,kind='stable'); M={b:int((B_==b).sum()) for b in BL}; DAYS={b:len(np.unique(T_[B_==b]))/96 for b in BL}
b_=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); l=pd.read_parquet('/tmp/work/s7_losses.parquet'); l=l[(l.node<1000)&(row[l.node.astype(int).clip(0,999)]>=0)&(l.jobs>0)].sort_values('last'); l['inc']=(l['last'].diff().fillna(1e9)>1800).cumsum()
J=pd.concat([pd.read_parquet(f,columns=['node','a','e']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(); J=J[(J.node<1000)&(J.node>=0)]; JN={n:(x.a.values[o:=np.argsort(x.a.values)],x.e.values[o]) for n,x in J.groupby('node')}
def busy(n,t):
    if n not in JN: return False
    a,e=JN[n]; k=np.searchsorted(a,t,'right'); return bool((e[max(0,k-300):k]>t).any())
EVL=[(r,int(k)) for r in range(N) for k in np.flatnonzero(EV[r])]
# targets: slot -> units, unit -> group, number of scorable slots per unit and per group, by block
def build(units,X,H):
    """units: (row, reference s, start s, group)"""
    S={}; info=[]
    for u,(r,ref,a,g) in enumerate(units):
        t=np.arange(int((ref-H*60)//900-t0-1),int((ref-X*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; c=close(t); t=t[(ref-c>=X*60)&(ref-c<=H*60)&(c>a)]; k=r*T+t; j=np.searchsorted(key,k); q=j<len(key); q[q]=key[j[q]]==k[q]
        if not q.any(): info.append((-1,g,0)); continue
        info.append((int(block[t[0]]),g,int(q.sum())))
        for s in k: S.setdefault(int(s),[]).append(u)
    return S,info
LU=[(r,(k+t0)*900.,-1.,k) for r,k in EVL]; SU=[(row[int(x.node)],x.last,-1.,int(x.inc)) for x in l.itertuples()]; JU=[(row[x.node],(b_.S[x.i] if b_.S[x.i]==b_.S[x.i] else b_.e[x.i]),b_.a[x.i],int(b_.inc[x.i])) for x in FN.itertuples() if x.node<1000 and row[x.node]>=0]; JI=[x.i for x in FN.itertuples() if x.node<1000 and row[x.node]>=0]
TG=dict(L=build(LU,30,90),S=build(SU,15,90),J=build(JU,15,90)); PR={}
for c,(S,info) in TG.items():
    I=pd.DataFrame(info,columns=['b','g','m']); PR[c,'unit']={b:I[(I.b==b)].m.values for b in BL}; PR[c,'group']={b:I[I.b==b].groupby('g').m.sum().values for b in BL}
JOBID=np.array(JI)
@njit
def merged(ts,W=4):
    c=0;q=-1
    for t in ts:
        if t>=q: c+=1; q=t+W
    return c
@njit
def lim95(p,K=400):
    d=np.zeros(K+1); d[0]=1.; hi=0
    for x in p:
        hi=min(hi+1,K)
        for i in range(hi,0,-1): d[i]=d[i]*(1-x)+d[i-1]*x
        d[0]*=1-x
    c=0.
    for i in range(K+1):
        c+=d[i]
        if c>=.95: return i
    return K
def hits(k):
    """k: slot keys of node alerts -> hits per standard (units, groups)"""
    o={}
    for c,(S,info) in TG.items():
        u=set()
        for x in k: u.update(S.get(int(x),()))
        o[c]=(u,{info[i][1] for i in u})
    return o
STD=[('L_event','L','unit',0),('L_time','L','group',1),('S_busy_inc','S','group',1),('J_job','J','unit',0),('J_inc','J','group',1)]
def evidence(al,blocks):
    """al: block -> alert keys; returns hits and 95% random limit per standard"""
    H={b:hits(al[b]) for b in blocks}; o={}
    for nm,c,lev,ix in STD:
        h=sum(len(H[b][c][ix]) for b in blocks); p=np.concatenate([1-np.exp(len(al[b])*np.log1p(-np.minimum(PR[c,lev][b],M[b]-1)/M[b])) for b in blocks]) if blocks else np.array([]); o[nm]=(h,int(lim95(p.astype('f8'))) if len(p) else 0)
    return o
@njit
def thin(n,t,S=4):
    k=np.zeros(len(n),np.bool_); ln,q=-1,-1
    for i in range(len(n)):
        if n[i]!=ln: ln=n[i]; q=-1
        if t[i]>=q: k[i]=True; q=t[i]+S
    return k
def jobs_hit(k): 
    u=set()
    for x in k: u.update(TG['J'][0].get(int(x),()))
    return len({JOBID[i] for i in u}),len({TG['J'][1][i][1] for i in u})
def real():
    O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); O=O[(O.cost=='merged')&O.budget.isin(BU)]; al={}; out=[]
    for r in O.itertuples():
        i='ABC'.index(r.set)
        for p,b in (('v',r.fold-1),('t',r.fold)):
            ix=np.flatnonzero(B_==b); s=Q[ix,i+3*(p=='v')]; k=key[ix[s>r.th]]; k=k[thin(k//T,k%T)] if len(k) else k; al[r.fold,r.set,r.budget,p]=k
    for r in O.itertuples():
        last={r.fold-1:al[r.fold,r.set,r.budget,'v']}; hist={**{b:(al[153,r.set,r.budget,'v'] if b==152 else al[b,r.set,r.budget,'t']) for b in range(152,r.fold-1)},**last}
        tj,ti=jobs_hit(al[r.fold,r.set,r.budget,'t']); nv=merged(np.sort(last[r.fold-1]%T))/DAYS[r.fold-1] if len(last[r.fold-1]) else 0.
        for e,A in (('last',last),('history',hist)):
            for nm,(h,L) in evidence(A,sorted(A)).items(): out.append((r.fold,r.budget,r.set,e,nm,h,L,nv,tj,ti))
    return pd.DataFrame(out,columns='fold budget cand evidence std hits limit notif test_jobs test_inc'.split())
EMPTY={}
for r,k in EVL:
    b=block[k-4] if k>=4 else -1
    if b in M and not busy(int(nodes[r]),(k+t0)*900.-1800): EMPTY.setdefault(k,[]).append(r)
LOSS={g:[(row[int(q.node)],q.last) for q in x.itertuples()] for g,x in l.groupby('inc')}
def synth(a):
    kind,r,d,p,rep=a; rng=np.random.default_rng([{'U':1,'I':2,'D':3}[kind],int(r*100),d,int(p*100),rep]); W={b:[] for b in BL}    # block -> list of notifications (arrays of keys)
    if kind=='I':
        for k,rs in EMPTY.items():
            if rng.random()<r: W[block[k-4]].append(np.array([q*T+k-4 for q in rs]))
    else:
        for g,xs in LOSS.items():
            if rng.random()<r:
                z=[]
                for q,S in xs:
                    t=int(np.floor((S-d*60)/900)-t0-1) if kind=='U' else int(np.ceil(S/900)-t0-1)
                    if 0<=t<T: z.append(q*T+t)
                if z:
                    b=block[z[0]%T]
                    if b in W: W[b].append(np.array(z))
    for i,b in enumerate(BL):
        n=rng.binomial(int(np.ceil(len(W[b])*(1/p-1))),1.) if len(W[b]) else 0
        if n: W[b]+= [np.array([key[j]]) for j in order[first[i]+rng.integers(0,M[b],n)]]
        rng.shuffle(W[b]) if len(W[b])>1 else None
    out=[]
    for f in FOLDS:
        for B in BU:
            v=W[f-1]; lo,hi=0,len(v)
            def rate(m): return merged(np.sort(np.concatenate(v[:m])%T))/DAYS[f-1] if m else 0.
            if rate(hi)>B:
                while hi-lo>1:
                    m=(lo+hi)//2
                    if rate(m)<=B: lo=m
                    else: hi=m
                phi=lo/len(v)
            else: phi=1.
            al={}
            for b in range(152,f+1):
                n=int(round(phi*len(W[b]))); k=np.unique(np.concatenate(W[b][:n])) if n else np.array([],'i8'); al[b]=k[thin(k//T,k%T)] if len(k) else k
            tj,ti=jobs_hit(al[f]); nv=rate(int(round(phi*len(v)))); test=al.pop(f)
            for e,A in (('last',{f-1:al[f-1]}),('history',al)):
                for nm,(h,L) in evidence(A,sorted(A)).items(): out.append((kind,r,d,p,rep,f,B,e,nm,h,L,nv,tj,ti,len(test)))
    return out
if __name__=='__main__':
    R=real(); R.to_parquet(f'/tmp/work/g5_{TAG}_real.parquet'); print('real models done',len(R),flush=True)
    G=[('U',r,d,p,k) for r in (.1,.2,.4,.8) for d in (15,30,60) for p in (.5,.1) for k in range(NR)]+[(x,r,0,p,k) for x in 'ID' for r in (.1,.2,.4,.8) for p in (.5,.1) for k in range(NR)]
    with Pool(int(sys.argv[4]) if len(sys.argv)>4 else 2) as P_: Z=[y for x in P_.imap_unordered(synth,G,chunksize=8) for y in x]
    Z=pd.DataFrame(Z,columns='kind r d p rep fold budget evidence std hits limit notif test_jobs test_inc test_alerts'.split()); Z.to_parquet(f'/tmp/work/g5_{TAG}_syn.parquet'); print('synthetic done',len(Z))
