"""Exploratory: what would faster detection of a lost node give to jobs on Marconi100, compared with prediction? Detector: no heartbeat for tau minutes.
(a) waiting time of the interrupted job between S + tau and the recorded end, on all its nodes; (b) jobs that were started on the node after its last sign of life; (c) silences of that length that are not losses, per day."""
import numpy as np, pandas as pd, glob, json
b=pd.read_parquet('/tmp/work/s3_base.parquet'); F=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet').merge(b[['i','a','e','nraw','period']],on='i'); F['S']=F.e+F.sil*60; rng=np.random.default_rng(0); out=[]
for per in ('test period','all'):
    f=F if per=='all' else F[F.period==per]; allj=b if per=='all' else b[b.period==per]; g=f[f.S.notna()].groupby('i').agg(inc=('inc','first'),a=('a','first'),e=('e','first'),n=('nraw','first'),S=('S','min')); loss=(allj.nraw*(allj.e-allj.a)/3600).sum(); late=g[g.a>=g.S]; run=g[g.a<g.S]
    print(per,'| jobs',len(allj),'loss',round(loss),'node-h | with a known last sign of life',len(g),'jobs',g.inc.nunique(),'incidents | started after it:',len(late),'jobs',late.inc.nunique(),'incidents,',round((late.n*(late.e-late.a)/3600).sum(),1),'node-h, median run',round(((late.e-late.a)/60).median(),1),'min, start after S, min',((late.a-late.S)/60).quantile([.1,.25,.5,.75,.9]).round(1).tolist())
    for tau in (1,2,3,5,8):
        w=(run.n*(run.e-run.S-tau*60).clip(lower=0)/3600); av=late[late.a>late.S+tau*60]; out.append(dict(period=per,tau=tau,wait_saved_nodeh=w.sum(),share_of_loss=w.sum()/loss,jobs_not_started_on_dead_node=len(av),their_nodeh=(av.n*(av.e-av.a)/3600).sum(),incidents=pd.concat([run[w>0],av]).inc.nunique()))
print(pd.DataFrame(out).round(3).to_string())
G=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob('/tmp/work/gaps_2*.parquet'))]); G['len']=(G.next-G['last'])/60; s=np.sort(G['last'].values); G['near']=np.searchsorted(s,G['last'].values+150,'right')-np.searchsorted(s,G['last'].values-150,'left'); G['newboot']=(G.b1-G.b0).abs()>60; days=len(np.unique((G['last']//86400).astype(int))); iso=G[G.near<=49]
print('days with data',days,'| silences >5 min per day: all',round(len(G)/days),'| fewer than 50 nodes at once',round(len(iso)/days,1),'| of these followed by a new boot time',round(iso.newboot.mean(),3)); 
for m in (5,8,10,15,20,30,60): x=iso[iso.len>m]; print('   silent longer than',m,'min: per day',round(len(x)/days,2),'share with a new boot time',round(x.newboot.mean(),3))
