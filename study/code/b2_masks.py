"""Rebuild the week rule and the shared-slot list of the replay from the released weekly counts (results/quality2.parquet) and the rebuilt occupancy grid, then compare with the released masks."""
import numpy as np, pandas as pd, json, sys
sys.path.insert(0,'/tmp/work/code'); from common import scor, obs, anom, shared, nodes, T as Tc, t0 as t0c, row
import os; os.chdir('/tmp/replay')
J=json.load(open('work/occ.json')); t0,T=J['t0'],J['T']; print('grid',t0,T,'cache',t0c,Tc)
o=np.unpackbits(np.load('work/occ.npy'),axis=1)[:,:T].astype(bool); fl=o.mean(0); d=np.diff(np.r_[0,(fl<.01).astype(int),0]); gap=np.zeros(T,bool)
for a,b in zip(np.nonzero(d==1)[0],np.nonzero(d==-1)[0]):
    if b-a>=144: gap[max(0,a-96):b+96]=1
W=((np.arange(T)+t0)*900//86400+3)//7; w=pd.read_parquet('/tmp/pkg/repo/results/quality2.parquet').set_index('week'); ok=w.index[(w.share<=.05)&(w.ev>=100)&(w.n>=500)]; g=gap|~np.isin(W,ok); np.save('work/gapr5.npy',g); print('weeks kept',len(ok),'slots kept',(~g).sum())
np.save('work/shared.npy',(np.flatnonzero(shared)+t0c)*900)
# scorable according to the public rule: 24 clean labels, job assigned, week kept, next nine labels known
off=t0c-t0; bad=np.zeros((len(nodes),T),bool); ob=bad.copy(); bad[:,off:off+Tc]=anom; ob[:,off:off+Tc]=obs
nrm=ob&~bad; c=np.cumsum(nrm,1,dtype='i4'); clean=np.zeros_like(nrm); clean[:,24:]=(c[:,24:]-c[:,:-24])==24
co=np.concatenate([np.zeros((len(nodes),1),'i4'),np.cumsum(ob,1,dtype='i4')],1); fo=np.zeros_like(nrm); i=np.arange(T-9); fo[:,:T-9]=(co[:,i+10]-co[:,i+1])==9
B=(((np.arange(T)+t0)*900).astype('datetime64[s]').astype('datetime64[M]').astype(int)//4)
el=clean&o[nodes]&~g; full=np.zeros((len(nodes),T),bool); full[:,off:off+Tc]=scor
for nm,x in (('clean & job & week',el),('same & follow-up known',el&fo)):
    m=B>=152; print(nm,'mine',int(x[:,m].sum()),'released',int(full[:,m].sum()),'differences',int((x[:,m]!=full[:,m]).sum()))
m=(B>=152); D=((el&fo)!=full)&m[None]; print('differences by month',pd.Series(np.flatnonzero(D.any(0))).map(lambda k: str(np.datetime64(int((k+t0)*900),'s'))[:7]).value_counts().sort_index().to_dict())
