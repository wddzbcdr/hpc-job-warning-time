"""Mira, addendum C step 4 (P2). Did the failing node board report a WARN event 15 to 90 min before the loss more often than in other windows of the same job?"""
import numpy as np, pandas as pd
z=np.load('/tmp/alcf/red/warn.npz'); t,b,m=z['t'],z['b'].astype(int),z['m']; boards={x:i for i,x in enumerate(z['boards'])}; msgs=z['msgs']; T0=pd.Timestamp('2013-01-01')
j=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); j['board']=j.LOCATION_x.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False) if 'LOCATION_x' in j else j.LOCATION.str.extract(r'^(R[0-9A-Z]{2}-M[01]-N\d\d)',expand=False)
j['S']=(j.t-T0).dt.total_seconds(); j['a']=(j.START_TIMESTAMP-T0).dt.total_seconds(); print('interrupted jobs',len(j),'with a node board',j.board.notna().sum()); j=j[j.board.notna()].reset_index(drop=True); j['b']=j.board.map(boards).fillna(-1).astype(int)
o=np.lexsort((t,b)); tb,bb,mb=t[o],b[o],m[o]; lo=np.searchsorted(bb,np.arange(len(boards)),'left'); hi=np.searchsorted(bb,np.arange(len(boards)),'right')
def ev(q,x,y): 
    if q<0: return np.array([],int)
    s=tb[lo[q]:hi[q]]; return np.arange(lo[q]+np.searchsorted(s,x,'left'),lo[q]+np.searchsorted(s,y,'right'))
W=75*60; R=[]; H=np.zeros(len(msgs)); C=np.zeros(len(msgs)); np_=0
for r in j.itertuples():
    x=max(r.S-5400,r.a); y=r.S-900; h=ev(r.b,x,y) if y>x else np.array([],int); k=max(0,int((r.S-5400-r.a)//W)); c=[ev(r.b,r.S-5400-(i+1)*W,r.S-5400-i*W) for i in range(k)]
    hz=len(h)>0; cs=np.mean([len(q)>0 for q in c]) if k else np.nan; R.append((r.Index,r.inc,r.ran_min,hz,cs,k,r.NODES_USED))
    if k:
        np_+=1; H[np.unique(mb[h])]+=1
        for q in c: C[np.unique(mb[q])]+=1/k
R=pd.DataFrame(R,columns='i inc ran hz cs k nodes'.split()); R.to_parquet('/tmp/alcf/red/crossover.parquet'); p=R[R.k>0]; d=(p.hz.astype(float)-p.cs)
print('all jobs that ran 15 min or more',(R.ran>=15).sum(),'a WARN on the board 15-90 min before the loss, while the job ran',R[R.ran>=15].hz.mean().round(3)); print('paired jobs',len(p),'incidents',p.inc.nunique(),'left out, too short',int((R.k==0).sum()))
rng=np.random.default_rng(0); g=pd.DataFrame(dict(inc=p.inc.values,d=d.values)).groupby('inc').d.agg(['sum','size']); s,n=g['sum'].values,g['size'].values; bt=[]; 
for _ in range(2000): q=rng.integers(0,len(s),len(s)); bt.append(s[q].sum()/n[q].sum())
print('hazard window',p.hz.mean().round(3),'control windows',p.cs.mean().round(3),'difference',d.mean().round(3),'95% CI',np.quantile(bt,[.025,.975]).round(3))
e=pd.DataFrame(dict(msg=msgs,hazard=H,control=C)); e['diff']=(e.hazard-e.control)/np_; print(e.sort_values('diff',ascending=False).head(12).round(3).to_string(index=False)); print(e.sort_values('diff').head(4).round(3).to_string(index=False))
