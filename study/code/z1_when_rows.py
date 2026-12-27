"""Addendum V, step 1 (Stampede): half-hourly rows of lost job-host pairs, of their matched controls, and of normally ended jobs (positive control).
Writes /tmp/work/when/pairs.parquet (one row per pair) and series.npz (rows of the pairs, sorted by pair and time).
usage: z1_when_rows.py"""
import glob, numpy as np, pandas as pd
P='/tmp/work/fresco/'; O='/tmp/work/when/'; rng=np.random.default_rng(0); NC=20; USE=['cpu','mem','memc','nfs','blk','cpudev','memdev']; say=lambda *x: print(*x,flush=True)
d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','last','nh','st','lim']); d['nodes']=d.nh.fillna(1).clip(lower=1); d['st']=d.st.astype(str); hosts=np.sort(d.host.unique())
slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).slot; t0,t1=float(slots.min()*600),float(slots.max()*600+600)
part=lambda s: np.minimum(((np.asarray(s,float)-t0)/(t1-t0)*20).astype(int),19)   # twentieths of the period: 12 = start of the later 40 %, pairs of twentieths = the ten blocks
L=pd.read_parquet(P+'k_losses.parquet'); L['unit']=hosts[L.unit.values]; L=L[L.S-L.a>=3*3600].reset_index(drop=True); L['part']=part(L.S); L['nodes']=L.nodes.fillna(1).clip(lower=1)
bad=set(d.jid[d.st=='NODE_FAIL']); C=d[~d.jid.isin(bad)&(d['last']-d.a>=3*3600)]; C=pd.DataFrame(dict(unit=C.host.values,job=C.jid.values,a=C.a.values.astype(float),age=(C['last']-C.a).values.astype(float),nodes=C.nodes.values,st=C.st.values,e=C.e.values.astype(float),lim=C.lim.values.astype(float))); C['pa'],C['pe']=part(C.a),part(C.a+C.age)
def pick(X,C,cond=None):
    """up to NC control pairs per case: same block of a tenth, and same side of the 60 % cut; nodes within a factor of two; at least as old as the case was"""
    out=[]; blk=C.pa.values//2; same=(blk==C.pe.values//2); G={}
    for b in range(10): c=C[same&(blk==b)].sort_values('nodes').reset_index(drop=True); G[b]=(c,c.nodes.values,c.age.values,c.job.values)
    for r in X.itertuples():
        c,n,age,job=G[r.part//2]; lo,hi=np.searchsorted(n,r.nodes/2,'left'),np.searchsorted(n,r.nodes*2,'right')
        if hi<=lo: continue
        i=np.unique(rng.integers(lo,hi,4000)); i=i[(age[i]>=r.S-r.a)&(job[i]!=r.job)]; i=rng.permutation(i)[:NC]
        out.append(pd.DataFrame(dict(id=r.Index,unit=c.unit.values[i],job=job[i],a=c.a.values[i],S=c.a.values[i]+r.S-r.a)))
    return pd.concat(out,ignore_index=True)
Q=pick(L,C); say('lost pairs',len(L),'incidents',L.inc.nunique(),'control pairs',len(Q),'losses with a control',Q.id.nunique())
# positive control: completed jobs that ended by themselves before 90 % of the requested time, one host per job
E=C[(C.st=='COMPLETED')&(C.e-C.a>=3.5*3600)&(C.e-C.a<.9*C.lim*60)]; E=E.iloc[rng.permutation(len(E))].drop_duplicates('job'); E=E.assign(S=E.e); E['part']=part(E.S); say('normally ended jobs available',len(E))
E=pd.concat([E[E.part<12].iloc[:20*300],E[E.part>=12].iloc[:20*90]]).reset_index(drop=True); W=pick(E,C); say('normal ends drawn',len(E),'controls',len(W))
A=pd.concat([L.assign(kind='loss',id=L.index)[['kind','id','inc','unit','job','a','S','nodes','part']],Q.assign(kind='loss_ctl'),E.assign(kind='end',id=E.index,inc=E.index)[['kind','id','inc','unit','job','a','S','nodes','part']],W.assign(kind='end_ctl')],ignore_index=True)
for k,X in (('loss_ctl',L),('end_ctl',E.assign(inc=E.index))): s=A.kind==k; A.loc[s,['inc','nodes','part']]=X[['inc','nodes','part']].reindex(A.id[s]).values
A['pid']=np.arange(len(A)); A.to_parquet(O+'pairs.parquet'); say(A.kind.value_counts().to_dict())
want=pd.MultiIndex.from_frame(A[['unit','job']].drop_duplicates()); R=[]; jobs=np.unique(A.job.values)
for f in sorted(glob.glob(P+'feat/*.parquet')):
    x=pd.read_parquet(f,columns=['t','host','jid']+USE); x=x[x.jid.isin(jobs)]; x=x[pd.MultiIndex.from_arrays([x.host,x.jid]).isin(want)]; R.append(x); 
R=pd.concat(R).sort_values(['host','jid','t'],kind='stable'); R=R[~R.duplicated(['host','jid','t'])]; say('rows',len(R)); k=R.host.values.astype('i8')*10**9+R.jid.values; new=np.r_[True,k[1:]!=k[:-1]]; st=np.flatnonzero(new); key=k[st]; en=np.r_[st[1:],len(k)]
np.savez(O+'series.npz',key=key,st=st,en=en,t=R.t.values.astype('i8'),X=R[USE].values.astype('f4'))
