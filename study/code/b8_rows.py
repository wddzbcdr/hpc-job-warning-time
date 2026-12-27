"""Features (public code) for the wanted rows on which an alert is possible. usage (from /tmp/replay): b8_rows.py OUTDIR RACK..."""
import sys; sys.path.insert(0,'scripts'); from replay_lib import *
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True); W=pd.read_parquet('/tmp/work/b8_want.parquet',columns=['n','t']).drop_duplicates(); D={n:np.sort(x.t.values) for n,x in W.groupby('n')}
for r in sys.argv[2:]:
    o_=f'{OUT}/{r}.npz'
    if os.path.exists(o_): continue
    O=[]
    for n,raw in nodes(r):
        if n not in D: continue
        X,y,o,bad,ev,el,fo=load(n,raw); w=D[n]; w=w[el[w]]
        if not len(w): continue
        A,B=feats(X,o,bad,w); O.append((np.full(len(w),n,'i2'),w.astype('i4'),A,B))
    if O: np.savez(o_,n=np.concatenate([a[0] for a in O]),t=np.concatenate([a[1] for a in O]),A=np.concatenate([a[2] for a in O]),B=np.concatenate([a[3] for a in O]))
    print(r,flush=True)
