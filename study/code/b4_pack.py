"""Pack the full scores of one training run into arrays ordered by (row, slot) and check them against the released cache (addendum B, step B1).
usage: b4_pack.py DIR OUT.npz [nocheck]"""
import sys, glob, os, numpy as np; sys.path.insert(0,'/tmp/work/code'); from common import *
D,OUT=sys.argv[1:3]; F=sorted(f for f in glob.glob(f'{D}/*.npz') if '.tmp' not in f); n=[];t=[];P_=[];fo=[]
for f in F: q=np.load(f); r=row[q['n'].astype(int)]; k=r>=0; n.append(r[k]); t.append(q['t'][k]); P_.append(q['P'][k]); fo.append(q['fo'][k])
n=np.concatenate(n); t=np.concatenate(t); Q=np.concatenate(P_); fo=np.concatenate(fo); key=n.astype('i8')*T+t; o=np.argsort(key,kind='stable'); key,Q,fo=key[o],Q[o],fo[o]; print('files',len(F),'slots',len(key),'unique',len(np.unique(key)),'follow-up known',int(fo.sum()))
np.savez(OUT,key=key,P=Q,fo=fo)
if len(sys.argv)>3: sys.exit()
for part,off in (('test',0),('val',3)):
    for i,s in enumerate('ABC'):
        r=[]
        for q in FOLDS:
            k=np.cumsum(z[f'{part}_{s}_{q}_key'].astype('i8')); k=row[k//T].astype('i8')*T+k%T; sc=z[f'{part}_{s}_{q}_score']; j=np.minimum(np.searchsorted(key,k),len(key)-1); hit=key[j]==k; d=np.abs(Q[j,off+i][hit]-sc[hit]); r.append((int(q),len(k),int((~hit).sum()),float(np.nanmax(d)) if hit.any() else None,int(np.sum(d>1e-6))))
        print(part,s,r)
