"""Addendum O4: risk-adapted checkpoint intervals on Mira or Theta; the calculation is the one of o1_risk_intervals.py (frozen) and o2_why.py (averaged failure times, exploratory).
usage: o4_alcf.py mira|theta"""
import sys, json, numpy as np, pandas as pd, time
from scipy.stats import norm
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SYS=sys.argv[1]; MAIN=int(hours(SYS)); CODE='/mnt/project-files/paper2/code/'; T0=time.time(); say=lambda *x: print(*x,flush=True); D='/tmp/work/'; P=f'{D}learn/{SYS}_'; G=1800.; NB=10; rng=np.random.default_rng(0); SH=.3
CK=cost(SYS,SH)
z=np.load(P+'in.npz'); base,jat,holder,jn,ja,je=float(z['base']),z['jat'],z['holder'],z['jn'],z['ja'],z['je']; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); T0_,T1_=meta['t0']-base,meta['t1']-base; c30,cut=T0_+.3*(T1_-T0_),meta['cut']-base; HF=int(np.ceil(c30/3600))
J=pd.DataFrame(dict(jid=np.arange(len(ja)),a=ja.astype(float),e=je.astype(float),nodes=jn.astype(float))); L=pd.read_parquet(P+'losses.parquet'); N=read(f'{SYS}_jobs')
# lost jobs by their number: on Theta 21 other jobs started in the same second with the same number of nodes as a lost one. The inputs of Mira hold 26 jobs that the table leaves out, but there start and size name one job each
if len(N)==len(J): assert (N.nodes.values==jn).all() and np.abs(N.a.values-base-ja).max()<1; s=read(f'{SYS}_losses').set_index('job').S.reindex(N.job.values).values-base
else: key=dict(zip(zip(np.round(L.a0.values),L.nodes.values),L.S0.values)); s=np.array([key.get((round(x),y),np.nan) for x,y in zip(J.a.values,J.nodes.values)])
assert np.isfinite(s).sum()==len(L); J['S']=s; J['lost']=np.isfinite(s)&(s>J.a.values); J.loc[~J.lost,'S']=np.nan; J=J[(J.a>=c30)&(J.e>J.a)&(J.nodes>0)].reset_index(drop=True); say(SYS,'jobs',len(J),'lost',int(J.lost.sum()),'of',int((L.a0>=c30).sum()),'losses')
at=np.full(len(ja),-1); at[J.jid.values]=np.arange(len(J)); V={nm:[np.load(P+f'full_{nm}_{s}.npy',mmap_mode='r') for s in (0,1,2)] for nm in ('hw','job','both')}; parts=[]; NH=V['hw'][0].shape[0]
for h in range(HF,min(HF+NH,len(jat))):
    ids=jat[h][holder]; g=ids>=0; j=at[ids[g]]; ok=j>=0
    if not ok.any(): continue
    u,ix=np.unique(j[ok],return_inverse=True); n_=np.bincount(ix); m=[np.bincount(ix,weights=np.nan_to_num(np.mean([v[h-HF][g][ok].astype('f4') for v in V[nm]],axis=0),nan=-15.))/n_ for nm in ('hw','job','both')]; parts.append(np.c_[u,np.full(len(u),2*h),np.array(m).T])
R=np.concatenate(parts); rj,rs=R[:,0].astype('i8'),R[:,1].astype('i8'); R=pd.DataFrame(R[:,2:].astype('f4'),columns=['usage','job','both']); has=np.zeros(len(J),bool); has[np.unique(rj)]=True; say('job hours with a score',len(R),'jobs',int(has.sum()),round(time.time()-T0),'s')
src=open(CODE+'o1_risk_intervals.py').read(); i0=src.index("new=np.cumsum(has)-1;"); i1=src.index("al=pd.read_pickle("); i2=src.index("inc=np.zeros(len(J),int)"); body=src[i0:i1]+src[i2:]; body=body.replace("/tmp/work/new/learned/o1_stampede_{SH}.csv",f"/tmp/work/new/learned/o4_{SYS}.csv").replace("/tmp/work/new/learned/o1_stampede_risk_{SH}.csv",f"/tmp/work/new/learned/o4_{SYS}_risk.csv"); exec(compile(body,'o1','exec'))
s2=open(CODE+'o2_why.py').read(); s2=s2[s2.index("wc=(c*n)[jc_]"):].replace("/tmp/work/new/learned/o2_formula.csv",f"/tmp/work/new/learned/o4_{SYS}_formula.csv").replace("/tmp/work/new/learned/o2_stampede.csv",f"/tmp/work/new/learned/o4_{SYS}_averaged.csv").replace("for g in (2,3,4,6,8,12)","for g in (3,4,6,8,12,16,24)"); exec(compile(s2,'o2','exec'))
