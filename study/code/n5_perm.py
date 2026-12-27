"""Exploratory, after the frozen test: exact null for the excess of 'when'. In every matched set (one lost job and its controls) any member is
equally likely to be the lost one if the score holds no time signal. usage: n5_perm.py stampede|theta|mira [wall]"""
import sys; src=open('/tmp/work/code/n1_who_when.py').read(); exec(compile(src[:src.index("for nm,s in NAMES:\n    v=load")],'n1','exec'))
B=4000; out=[]; idK=meta_K.id
S_R,S_K={},{}
for nm,s in NAMES:
    v=load(nm,s); S_R.setdefault(nm,[]).append(when(R,look(v,R))); S_K.setdefault(nm,[]).append(when(K,look(v,K))); del v
for nm in S_R:
    wr,wk=pd.concat(S_R[nm],axis=1).mean(axis=1),pd.concat(S_K[nm],axis=1).mean(axis=1); g=wk.groupby(idK.reindex(wk.index).values)
    for late in (False,True):
        ids=[i for i in wr.index if meta_R.late[i]==late and i in g.groups and len(g.get_group(i))>=5]; sets=[np.r_[wr[i],g.get_group(i).values] for i in ids]; inc=meta_R.inc[ids].values; u,ix=np.unique(inc,return_inverse=True); cnt=np.bincount(ix)
        def stat(pickidx): d=np.array([x[k]-(x.sum()-x[k])/(len(x)-1) for x,k in zip(sets,pickidx)]); return (np.bincount(ix,weights=d)/cnt).mean()
        obs=stat([0]*len(sets)); nul=np.array([stat([int(rng.integers(len(x))) for x in sets]) for _ in range(B)]); out.append(dict(system=SYS,wall=WALL,model=nm,period='later' if late else 'selection',losses=len(ids),incidents=len(u),excess=obs,null_sd=nul.std(),p_two=(1+(np.abs(nul)>=abs(obs)).sum())/(B+1)))
O=pd.DataFrame(out); O.to_csv(D+f'n5_{SYS}{"_wall" if WALL else ""}.csv',index=False); print(O.round(4).to_string(index=False))
