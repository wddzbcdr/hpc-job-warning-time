"""How much of a nominal lead reaches the running job? A perfect warning is issued X minutes before the time that a study would use as the failure (T = recorded end of the job, or the label on Marconi100).
Jobs that started after the node was lost stay in the denominator. It reaches the job in time if the job was already running and one checkpoint of 30% of its memory is finished before the loss S. Reference: the same warning X minutes before S itself.
Output: share of incidents reached (jobs of an incident averaged) with bootstrap intervals, and share of the lost node-hours kept."""
import sys, numpy as np, pandas as pd; sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SCH=sys.argv[1] if len(sys.argv)>1 else 'partner'; T='/tmp/work/tables/'; X=np.array([1,2,3,4,5,6,8,10,12,15,18,20,22,25,28,30,35,40,45,50,55,60,70,80,90,100,110,120,180,240,360]); rng=np.random.default_rng(0)
CK=dict(m100=cost('m100',scheme=SCH),mira=cost('mira'),theta=cost('theta'))
b=pd.read_parquet('/tmp/work/s3_base.parquet'); b=b[b.S.notna()&(b.cause=='silent node')]; m=pd.DataFrame(dict(S=b.S,a=b.a.astype(float),E=b.e.astype(float),L=b.e+60*b.labl,nodes=b.n,inc=b.inc))
D=dict(m100=m)
for s in ('mira','theta'):
    d=pd.read_parquet(f'{T}{s}_losses.parquet').sort_values('S'); d['inc']=jc.incidents(d.S.values); D[s]=d[['S','a','E','nodes','inc']]
out=[]
for s,d in D.items():
    d=d.copy(); d['a']=d.a.astype(float); C=np.asarray(CK[s](d.nodes.values.astype(float)),float); d['C']=C; nh=(d.S-d.a)/3600*d.nodes; print(s,'jobs',len(d),'incidents',d.inc.nunique(),'started after the loss',int((d.a>=d.S).sum()),'checkpoint min median',np.median(C).round(1))
    for clock in ('S','E','L'):
        if clock not in d: continue
        q=d[d[clock].notna()]; w=np.maximum(q.S-q.a,0)/3600*q.nodes; 
        for x in X:
            t=q[clock]-60*x; ok=(t>q.a)&(t+60*q.C<=q.S); running=(t>q.a); early=(t+60*q.C<=q.S); inc=ok.groupby(q.inc).mean().values; bs=inc[rng.integers(0,len(inc),(2000,len(inc)))].mean(1)
            v=((t-q.a)/3600*q.nodes*ok).groupby(q.inc).sum().values; W=w.groupby(q.inc).sum().values; ix=rng.integers(0,len(W),(2000,len(W))); r=v[ix].sum(1)/W[ix].sum(1)
            out.append(dict(system=s,clock=clock,lead=x,incidents=len(inc),jobs=len(q),reached=inc.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),running=running.groupby(q.inc).mean().mean(),before=early.groupby(q.inc).mean().mean(),kept=v.sum()/W.sum(),kept_lo=np.quantile(r,.025),kept_hi=np.quantile(r,.975)))
# the same incidents, two clocks: difference of the shares, incidents resampled together
P=[]
for s,d in D.items():
    d=d.copy(); d['a']=d.a.astype(float); C=np.asarray(CK[s](d.nodes.values.astype(float)),float)
    for clock in ('E','L'):
        if clock not in d: continue
        g=d[clock].notna().values; q=d[g]; c=C[g]
        for x in (5,15,30,60): r=lambda T: ((T-60*x>q.a)&(T-60*x+60*c<=q.S)).groupby(q.inc).mean().values; v=r(q.S)-r(q[clock]); b=v[rng.integers(0,len(v),(4000,len(v)))].mean(1); P.append(dict(system=s,clock=clock,lead=x,incidents=len(v),to_loss=r(q.S).mean(),to_record=r(q[clock]).mean(),difference=v.mean(),lo=np.quantile(b,.025),hi=np.quantile(b,.975)))
P=pd.DataFrame(P); P.to_csv(f'/tmp/work/new/effective/w1_paired{"" if SCH=="partner" else "_"+SCH}.csv',index=False); print(P.round(3).to_string())
O=pd.DataFrame(out); O.to_csv(f'/tmp/work/new/effective/w1_effective_lead{"" if SCH=="partner" else "_"+SCH}.csv',index=False)
print((100*O[O.lead.isin([5,15,30,60])][['reached','lo','hi','kept','kept_lo','kept_hi','running','before']]).round(0).assign(k=O.system+' '+O.clock+' '+O.lead.astype(str)).to_string(index=False))
best=O.loc[O.groupby(['system','clock']).reached.idxmax(),['system','clock','lead','reached','kept']]; print(best.round(2).to_string(index=False)); best=O.loc[O.groupby(['system','clock']).kept.idxmax(),['system','clock','lead','reached','kept']]; print(best.round(2).to_string(index=False))
