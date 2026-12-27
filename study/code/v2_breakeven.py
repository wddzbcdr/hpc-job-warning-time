"""Break-even precision of a warning: every alert makes the job on that node write one checkpoint (C(n) minutes on n nodes). p* = mean cost of an alert / mean node-hours a true alert saves. Costs: alerts fall on busy nodes in proportion to node time. Savings: the observed losses, lead X, only if the checkpoint fits in X. Work that is safe: none, or everything up to the last periodic checkpoint every tau hours. CI: bootstrap over incidents."""
import numpy as np, pandas as pd, glob
exec(open('/tmp/work/code/v1_lead_needed.py').read().split("XS=(1,2")[0]); rng=np.random.default_rng(0)
def mix(n,h): w=n*h; return n.astype(float),w/w.sum()
j=pd.read_parquet('/tmp/alcf/red/jobs.parquet',columns=['START_TIMESTAMP','END_TIMESTAMP','NODES_USED']); h=(j.END_TIMESTAMP-j.START_TIMESTAMP).dt.total_seconds()/3600; u=h.gt(0)&j.NODES_USED.gt(0); J={'Mira':mix(j.NODES_USED[u].values,h[u].values)}
j=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet',columns=['a','e','NODES_USED']); h=(j.e-j.a)/3600; u=h.gt(0)&j.NODES_USED.gt(0); J['Theta']=mix(j.NODES_USED[u].values,h[u].values)
L=pd.concat([pd.read_parquet(f,columns=['job','a','e','nn']) for f in sorted(glob.glob('/tmp/work/jobs_2[0-2]-*.parquet'))]).drop_duplicates(['job','a','e']); h=(L.e-L.a)/3600; u=h.gt(0)&L.nn.gt(0); J['Marconi100, 2 GB/s per node']=J['Marconi100, 50 GB/s shared']=mix(L.nn[u].values,h[u].values)
out=[]
for k,(q,mem,bw) in S.items():
    q=q[q.R.notna()]; n=q.n.values.astype(float); R=q.R.values; jn,jw=J[k]; ic=q.inc.values; ui=np.unique(ic); G=[np.flatnonzero(ic==i) for i in ui]; bt=[np.concatenate([G[i] for i in rng.integers(0,len(G),len(G))]) for _ in range(1000)]
    for phi in (.1,.3,1.):
        C=phi*mem*n/bw(n)/60; Cj=phi*mem*jn/bw(jn)/60; cost=(Cj/60*jn*jw).sum()
        for X in (5,10,15,30):
            for nm,W in (('no checkpoints',R-X),('every 4 h',(R-X)%240),('hourly',(R-X)%60)):
                sv=n*np.where((R>X)&(C<=X),W,0)/60; b_=sv.mean(); ci=np.quantile([sv[i].mean() for i in bt],[.025,.975]) if b_>0 else (np.nan,np.nan); out.append(dict(system=k,phi=phi,lead=X,work=nm,cost=cost,saved=b_,pstar=cost/b_ if b_>0 else np.inf,lo=cost/ci[1] if b_>0 else np.nan,hi=cost/ci[0] if b_>0 else np.nan))
O=pd.DataFrame(out); O.to_parquet('/tmp/work/v2_breakeven.parquet'); pd.set_option('display.width',240)
O['txt']=[f'{100*p:.1f}% ({100*l:.1f}-{100*h_:.1f})' if np.isfinite(p) else 'never' for p,l,h_ in zip(O.pstar,O.lo,O.hi)]
print(O[O.phi.isin([.1,.3])].pivot_table(index=['system','phi','work'],columns='lead',values='txt',aggfunc='first').to_string()); print(O[O.phi==1].pivot_table(index=['system','phi','work'],columns='lead',values='txt',aggfunc='first').to_string()); print(O.drop_duplicates(['system','phi'])[['system','phi','cost']].round(2).to_string(index=False))
