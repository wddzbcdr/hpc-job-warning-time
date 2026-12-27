"""Mira, exploratory follow-up of P3. (1) the same choice with 'none' allowed (validation hits must exceed the 95% limit of the same number of alerts on random boards); (2) node standard counted by incident (board events within 30 min are one) instead of by board; (3) net node-hours if every alert makes the job on that board write one checkpoint of C minutes.
Which job ran on a board: Cobalt block names give torus corners; the midplane of a corner is learnt from events that carry both a 512-node block and a location."""
import numpy as np, pandas as pd, re, glob, sys
exec(open('/tmp/work/code/m9_select.py').read().split("R=pd.DataFrame(R); R.to_parquet")[0].replace("print('split at'","0 and print('split at'"))
R=pd.DataFrame(R); rng=np.random.default_rng(0); boards=z['boards']
# incident id of board events
o=np.argsort(FE[:,0]); FE=FE[o]; finc=np.r_[0,np.cumsum(np.diff(FE[:,0])>1800)]
def hits(a,ab,rt,rb,start=None): return caught(a,ab,rt,rb,start) if len(a) else np.zeros(len(rt),bool)
for i,r in R.iterrows():
    a,ab=AL[(r.q,r.c)]
    for nm,lo,hi in (('tr',t0,cut),('te',cut,t1)):
        u=(a>=lo)&(a<hi); w=(FE[:,0]>=lo)&(FE[:,0]<hi); h=hits(a[u],ab[u],FE[w,0],FE[w,1]); R.loc[i,nm+'_inc']=len(np.unique(finc[w][h]))
def null95(a,rt,rb,start,n=300): return np.quantile([hits(a,rng.integers(0,NB,len(a)),rt,rb,start).sum() for _ in range(n)],.95) if len(a) else 0
# job on a board: the midplanes of every partition, read from the hardware log itself by al1_mira_partitions.py (addendum AD). Until 26 December 2026 the midplanes
# were derived from the partition name here; one midplane was mistaken for another, and partitions that leave out midplanes received too many of them.
PT=pd.read_csv('/mnt/project-files/paper2/results/checks/mira_partitions.csv',keep_default_na=False); assert (PT.midplanes==PT.midplanes_expected).all() and (PT.events_outside==0).all()
J=pd.read_parquet('/tmp/alcf/red/jobs.parquet',columns=['COBALT_JOBID','START_TIMESTAMP','END_TIMESTAMP','NODES_USED','LOCATION']); J=J[J.LOCATION.notna()&J.START_TIMESTAMP.notna()]; J['a']=(J.START_TIMESTAMP-T0).dt.total_seconds(); J['e']=(J.END_TIMESTAMP-T0).dt.total_seconds(); mpi={x:i for i,x in enumerate(sorted({b_[:6] for b_ in boards}))}; assert len(mpi)==96
U={p:[mpi[m] for m in l.split()] for p,l in zip(PT['partition'],PT['list'])}; ok=np.array([len(U.get(str(l),()))>0 for l in J.LOCATION]); print('jobs with a place',int(ok.sum()),'of',len(ok)); assert (J.LOCATION[~ok]=='UNKNOWN').all() and (~ok).sum()==2; J=J[ok]
rows=[(p,a,e,n) for l,a,e,n in zip(J.LOCATION,J.a,J.e,J.NODES_USED) for p in U[l]]; K=np.array(rows); K=K[np.lexsort((K[:,1],K[:,0]))]; ps=np.searchsorted(K[:,0],np.arange(len(mpi)+1)); b2m=np.array([mpi[x[:6]] for x in boards])
@njit
def cost(p,t,ps,K):
    c=0.; nrun=0
    for i in range(len(p)):
        lo,hi=ps[p[i]],ps[p[i]+1]; k=lo+np.searchsorted(K[lo:hi,1],t[i],'right')-1; q=0
        while k>=lo and q<200:
            if K[k,2]>t[i]: c+=K[k,3]; nrun+=1; break
            k-=1; q+=1
    return c,nrun
tej=j[j.S>=cut]; trj=j[j.S<cut]
def value(q,c):
    a,ab=AL[(q,c)]; u=a>=cut; a,ab=a[u],ab[u]; o=np.argsort(a); a,ab=a[o],ab[o]; n,_=cost(b2m[ab],a,ps,K); sv=0.;svh=0.;pr=0
    for S,s,bb,nn in zip(tej.S,tej.a,tej.b,tej.NODES_USED):
        w=(ab==bb)&(a>=max(S-5400,s))&(a<=S-900)
        if w.any(): x=a[w].min()-s; pr+=1; sv+=nn*x/3600; svh+=nn*(x%3600)/3600
    return n,pr,sv,svh
print('test period: node-hours lost by interrupted jobs',round((tej.NODES_USED*(tej.S-tej.a)/3600).sum()))
out=[]
for B in (.1,.25,.5,1,2,5):
    e=R[R.tr_rate<=B]
    for std,col in (('node, by board','tr_node'),('node, by incident','tr_inc'),('job','tr_job')):
        x=e.sort_values([col,'tr_rate'],ascending=[False,True]).iloc[0]; a,ab=AL[(x.q,x.c)]; u=a<cut; w=FE[:,0]<cut; lim=null95(a[u],trj.S.values,trj.b.values,trj.a.values) if std=='job' else null95(a[u],FE[w,0],FE[w,1],None); ch=x[col]>lim; n,pr,sv,svh=value(x.q,x.c); out.append(dict(budget=B,standard=std,rule=f'{x.msg} x{int(x.c)}',train_hits=int(x[col]),limit=lim,deploy=bool(ch),test_rate=round(x.te_rate,3),test_inc=int(x.te_inc),protected=pr,saved=round(sv),cost_C5=round(n*5/60),net_C5=round(sv-n*5/60),net_hourly=round(svh-n*5/60)))
O=pd.DataFrame(out); pd.set_option('display.width',230); print(O.to_string(index=False)); O.to_parquet('/tmp/alcf/red/value.parquet')
best=[]
for B in (1,2,5):
    e=R[R.te_rate<=B].sort_values('te_job',ascending=False).head(3)
    for x in e.itertuples(): n,pr,sv,svh=value(x.q,x.c); best.append((B,x.msg,x.c,round(x.te_rate,2),pr,round(sv),round(n*5/60),round(sv-n*5/60),round(svh-n*5/60),round(sv/n*60,2) if n else None))
print('best in hindsight: budget, rule, c, rate, protected, saved, cost at C=5, net, net with hourly checkpoints, break-even C (min)'); [print('  ',*b_) for b_ in best]
