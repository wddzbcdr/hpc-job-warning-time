"""Full score table of one training run (addendum B): every slot on which an alert can be raised (24 clean observed slots before, node in a job, no gap), validation and test block of each fold. Same features and code as the public replay3.py, but slots whose next nine labels are partly missing are kept and flagged (fo), because a node that is lost often has no label afterwards.
usage (from /tmp/replay): OMP_NUM_THREADS=1 python3 /tmp/work/code/b3_score.py MODELDIR_PATTERN OUTDIR RACK...   pattern uses {q} {s}"""
import sys, pickle; sys.path.insert(0,'scripts'); from replay_lib import *
PAT,OUT=sys.argv[1:3]; os.makedirs(OUT,exist_ok=True)
M={(q,s):pickle.load(open(PAT.format(q=q,s=s),'rb')) for q in range(153,159) for s in 'ABC'}
for m in M.values(): m._n_threads=1
for r in sys.argv[3:]:
    o_=f'{OUT}/{r}.npz'
    if os.path.exists(o_): continue
    O=[]
    for n,raw in nodes(r):
        X,y,o,bad,ev,el,fo=load(n,raw); w=np.flatnonzero(el&(BLK>=152))
        if not len(w): continue
        A,B=feats(X,o,bad,w); b=BLK[w]; C=np.concatenate([A,B],1); P=np.full((len(w),6),np.nan,'f4')
        for i,Q in enumerate((A,B,C)):
            for q in np.unique(b):
                k=b==q
                if q>=153: P[k,i]=M[q,'ABC'[i]].predict_proba(Q[k])[:,1]
                if q+1<=158: P[k,3+i]=M[q+1,'ABC'[i]].predict_proba(Q[k])[:,1]
        O.append((np.full(len(w),n,'i2'),w.astype('i4'),fo[w],P))
    np.savez(o_+'.tmp.npz',n=np.concatenate([a[0] for a in O]),t=np.concatenate([a[1] for a in O]),fo=np.concatenate([a[2] for a in O]),P=np.concatenate([a[3] for a in O])); os.replace(o_+'.tmp.npz',o_); print(r,flush=True)
