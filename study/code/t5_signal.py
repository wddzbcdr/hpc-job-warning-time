"""Theta, addendum F: P2 (did the failing node warn 15 to 90 min before the failure more often than in other windows of the same job?) and P4 (signal before the job started versus first signal while it ran; control = other job starts on the same node, 2 to 14 days away)."""
import sys, json, glob; sys.path.insert(0,'/tmp/work/code'); import numpy as np, pandas as pd
rng=np.random.default_rng(0); D=pd.read_parquet('/tmp/alcf/red/theta_node.parquet'); h=json.load(open('/tmp/alcf/red/theta_shift.json'))['shift']; D['t']+=h*3600; F=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); J=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet'); Q=F[F.j>=0].copy(); Q['run_h']=Q.run/60
MCE=D.key.astype(str).str.startswith('MCE'); sig_all=D[D.fatal<2]; SIG={'all warnings':sig_all,'corrected machine checks only':sig_all[MCE[sig_all.index]&(sig_all.fatal==0)]}; KILL={n:np.sort(x.S.values) for n,x in F.groupby('nid')}
def table(d,own=True):
    s={n:x.t.values.astype(float) for n,x in d[d.nid.isin(Q.nid)].groupby('nid')}
    if own: s={n:np.sort(np.r_[s.get(n,np.zeros(0)),KILL[n]]) for n in KILL}
    return {n:np.sort(v) for n,v in s.items()}
cnt=lambda s,a,b:np.searchsorted(s,b,'right')-np.searchsorted(s,a,'left')
def ci(v,g,n=2000):
    x=pd.DataFrame(dict(g=g,v=v)).dropna().groupby('g').v.mean().values; b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]; return x.mean(),np.quantile(b,.025),np.quantile(b,.975),len(x)
out={}
for nm,d in SIG.items():
    S=table(d,own=False); W=75*60; R=[]
    for r in Q.itertuples():
        s=S.get(r.nid,np.zeros(0)); x=max(r.S-5400,r.a); y=r.S-900; hz=y>x and cnt(s,x,y)>0; k=max(0,int((r.S-5400-r.a)//W)); c=np.mean([cnt(s,r.S-5400-(i+1)*W,r.S-5400-i*W)>0 for i in range(k)]) if k else np.nan; R.append((r.inc,r.run,hz,c,k))
    R=pd.DataFrame(R,columns='inc run hz c k'.split()); p=R[R.k>0]; m=ci((p.hz-p.c).values,p.inc.values); ran=R[R.run>=15]
    print(f'P2 {nm}: jobs that ran 15 min or more {len(ran)}, warned 15-90 min before {ran.hz.mean():.3f}; paired {len(p)} jobs, {p.inc.nunique()} incidents: before the failure {p.hz.mean():.3f}, other windows {p.c.mean():.3f}, difference by incident {m[0]:+.3f} [{m[1]:+.3f} to {m[2]:+.3f}]'); out['P2 '+nm]=m
# other jobs on the failing nodes
fn=np.sort(Q.nid.unique()); L=[]
for c in np.array_split(np.arange(len(J)),12):
    x=J.LOCATION.iloc[c].astype(str).str.split(',').explode(); q=x.str.partition('-'); lo=pd.to_numeric(q[0],errors='coerce'); hi=pd.to_numeric(q[2].where(q[1]=='-',q[0]),errors='coerce'); ok=lo.notna()&hi.notna(); lo,hi=lo[ok].values.astype(int),hi[ok].values.astype(int); ix=x.index[ok].values; i0=np.searchsorted(fn,lo); i1=np.searchsorted(fn,hi,'right'); n=i1-i0; k=n>0; r=np.repeat(np.flatnonzero(k),n[k]); off=np.concatenate([np.arange(a,b) for a,b in zip(i0[k],i1[k])]) if k.any() else np.zeros(0,int); L.append(pd.DataFrame(dict(nid=fn[off],j=ix[r])))
L=pd.concat(L).drop_duplicates(); L['a']=J.a.values[L.j]; L['e']=J.e.values[L.j]; L=L[L.e>L.a].sort_values(['nid','a']); L.to_parquet('/tmp/alcf/red/theta_nodejobs.parquet'); BY={n:x for n,x in L.groupby('nid')}; print('job rows on the failing nodes',len(L))
def p4(S,q,back=86400.,X=900.,nm=''):
    R=[]
    for r in q.itertuples():
        s=S.get(r.nid,np.zeros(0)); k=KILL[r.nid]; b=cnt(s,r.a-back,r.a-1e-3)>0; du=(not b) and r.S-X>r.a and cnt(s,r.a,r.S-X)>0; x=BY[r.nid]; d=np.abs(x.a.values-r.a); x=x[(d>=2*86400)&(d<=14*86400)]; run=r.S-r.a; ok=np.array([not ((k>=y-back-86400)&(k<=y+run+86400)).any() for y in x.a.values],bool) if len(x) else np.zeros(0,bool); x=x[ok]
        if len(x)>60: x=x.sample(60,random_state=int(rng.integers(1e9)))
        cb=[cnt(s,y-back,y-1e-3)>0 for y in x.a.values]; g=x[(x.e-x.a)>=run]; cd=[(cnt(s,y-back,y-1e-3)==0) and run>X and cnt(s,y,y+run-X)>0 for y in g.a.values]; R.append((r.inc,b,du,np.mean(cb) if cb else np.nan,np.mean(cd) if cd else np.nan))
    R=pd.DataFrame(R,columns='inc before during cb cd'.split()); xb,xd=(R.before-R.cb),(R.during-R.cd); A,B_,C=ci(xb.values,R.inc.values),ci(xd.values,R.inc.values),ci((xb-xd).values,R.inc.values)
    print(f'P4 {nm}: jobs {len(R)}, incidents {R.inc.nunique()} | before {R.before.mean():.3f} (control {R.cb.mean():.3f}) excess {A[0]:+.3f} [{A[1]:+.3f} to {A[2]:+.3f}] | during {R.during.mean():.3f} (control {R.cd.mean():.3f}) excess {B_[0]:+.3f} [{B_[1]:+.3f} to {B_[2]:+.3f}] | difference {C[0]:+.3f} [{C[1]:+.3f} to {C[2]:+.3f}] on {C[3]} incidents'); out['P4 '+nm]=C; return R
q=Q[Q.S>Q.a]; S=table(SIG['all warnings']); p4(S,q,nm='main, all warnings, 24 h'); p4(S,q[q.run<180],nm='ran under 3 h'); p4(S,q[q.run>=180],nm='ran 3 h or more'); p4(table(SIG['corrected machine checks only']),q,nm='corrected machine checks'); p4(S,q,back=7*86400.,nm='7 days'); p4({n:v for n,v in KILL.items()},q,nm='earlier node failures only'); json.dump({k:[float(x) for x in v] for k,v in out.items()},open('/tmp/alcf/red/theta_signal.json','w'))
