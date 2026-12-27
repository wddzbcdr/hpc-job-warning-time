"""Addendum B, step B4: train on the time of node loss instead of the time of the label, everything else unchanged (learner, features, training weeks, negatives).
Variants: V0 released label positives; P losses with a NODE_FAIL job (primary); P2 all losses with a job on the node; V1 all label events, confirmed losses moved from L to S; V2 confirmed losses at S; V3 the same events at L.
usage (from /tmp/replay): b10_train.py SEED VARIANT...   writes /tmp/replay/work/rep/loss/<variant>_<seed>_<fold>_<set>.pkl"""
import sys, glob, pickle, time, os; sys.path.insert(0,'scripts'); from replay_lib import *
from sklearn.ensemble import HistGradientBoostingClassifier as H
seed=int(sys.argv[1]); os.makedirs('work/rep/loss',exist_ok=True); Z=[np.load(f) for f in sorted(glob.glob('work/rep/s1/*.npz'))]; Z=[z for z in Z if z['A'].ndim==2 and len(z['t'])]
n=np.concatenate([z['n'] for z in Z]).astype('i8'); t=np.concatenate([z['t'] for z in Z]).astype('i8'); L=np.concatenate([z['lead'] for z in Z]).astype('i8'); A=np.concatenate([z['A'] for z in Z]); B=np.concatenate([z['B'] for z in Z]); del Z
R=[np.load(f) for f in sorted(glob.glob('work/rep/rows/*.npz'))]; rn=np.concatenate([z['n'] for z in R]).astype('i8'); rt=np.concatenate([z['t'] for z in R]).astype('i8'); rA=np.concatenate([z['A'] for z in R]); rB=np.concatenate([z['B'] for z in R]); del R
W=pd.read_parquet('/tmp/work/b8_want.parquet'); W=W[W.kind==1]; loss=pd.read_parquet('/tmp/work/s7_losses.parquet').reset_index(drop=True); W['nf']=loss.nf.values[W.uid.values]>0; near=set((W.n*T+W.t).tolist()); k1=dict(zip((W.n*T+W.t).tolist(),W.nf.tolist())); rk=rn*T+rt; isl=np.array([k in near for k in rk.tolist()]); nf=np.array([k1.get(k,False) for k in rk.tolist()])
E=pd.read_parquet('/tmp/work/b7_event_loss.parquet'); ok=E.S.notna()&(E.lag<=45)&(E.newboot|(E.near<=49)); E['ok']=ok; ek=dict(zip((E.n*T+E.k).tolist(),zip(E.S.tolist(),ok.tolist())))
near8=L<=8; ev=[ek.get(x,(np.nan,False)) for x in (n*T+t+L+1)[near8].tolist()]; S=np.full(len(t),np.nan); C=np.zeros(len(t),bool); S[near8]=[e[0] for e in ev]; C[near8]=[e[1] for e in ev]; close=(t+t0+1)*900.; dS=(S-close)/60; lab=(L>=2)&(L<=6); neg=(L>8)&~np.isin(n*T+t,np.array(sorted(near)))
b=BLK[t]; rb=BLK[rt]; end={q:np.flatnonzero(BLK==q)[-1] for q in np.unique(BLK)}; atS=(dS>=30)&(dS<=90)
def parts(v):
    """positives among the stored samples, and among the extra rows"""
    if v=='V0': return lab,None
    if v=='V1': return np.where(C,atS,lab),None
    if v=='V2': return C&atS,None
    if v=='V3': return C&lab,None
    if v=='P': return None,isl&nf
    if v=='P2': return None,isl
for v in sys.argv[2:]:
    p,q_=parts(v); st=time.time()
    for q in range(153,159):
        base=(b<q-1)&(t<end[q-2]-96); nn=base&(neg if v!='V0' else L>8); 
        if q_ is None: i=np.flatnonzero(nn|(base&p)); y=p[i]; XA,XB=A[i],B[i]
        else: i=np.flatnonzero(nn); j=np.flatnonzero(q_&(rb<q-1)&(rt<end[q-2]-96)); XA=np.concatenate([A[i],rA[j]]); XB=np.concatenate([B[i],rB[j]]); y=np.r_[np.zeros(len(i),bool),np.ones(len(j),bool)]
        for s in 'ABC':
            X=XA if s=='A' else XB if s=='B' else np.concatenate([XA,XB],1); m=H(max_iter=150,learning_rate=0.07,max_leaf_nodes=31,min_samples_leaf=60,l2_regularization=1,max_features=0.3,early_stopping=False,class_weight='balanced',random_state=seed).fit(X,y); pickle.dump(m,open(f'work/rep/loss/{v}_{seed}_{q}_{s}.pkl','wb'))
        print(v,seed,q,'rows',len(y),'positives',int(y.sum()),round(time.time()-st),flush=True)
