"""The same alerts scored against three times of failure (loss S, recorded end E, label L) at minimum leads of 5, 15, 30 and 60 minutes (Marconi100, test blocks).
Losses: jobs that ended with NODE_FAIL whose failing node has a heartbeat (S), a label (L) and lies in the public replay. An alert counts if it is on the failing node ``lead`` to 90 minutes before the time used.
'job' = in addition the interrupted job must already be running. Expected: the same alerts on random nodes."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'/tmp/tk2'); import jobclock as jc
b=pd.read_parquet('/tmp/work/s3_base.parquet'); blocks=pd.read_parquet('/tmp/work/x1_blocks.parquet').set_index('block'); N=int(round(blocks.units.mean()))
print(b.cause.value_counts().to_string()); print(b.period.value_counts().to_string())
d=b[b.S.notna()&b.labl.notna()&b.node.notna()&(b.cause=='silent node')&b.kept.astype(bool)].copy(); print('losses with all three clocks in the replay',len(d),'incidents',d.inc.nunique())
d['L']=d.e+60*d.labl; d['E']=d.e.astype(float); x=pd.DataFrame(dict(job=d.job,unit=d.node.astype(int),a=d.a.astype(float),nodes=d.n,inc=d.inc,S=d.S,E=d.E,L=d.L)); print('median delays by loss',((x.E-x.S)/60).median().round(1),((x.L-x.S)/60).median().round(1),'by incident',((x.E-x.S)/60).groupby(x.inc).mean().median().round(1),((x.L-x.S)/60).groupby(x.inc).mean().median().round(1))
x['block']=-1
for k,r in blocks.iterrows(): x.loc[(x.S>=r.start)&(x.S<r.stop+3*3600),'block']=k
x=x[x.block>=153]; print('in the test blocks',len(x),x.inc.nunique())
R=[]
for s in (0,1,2):
    A=pd.read_parquet(f'/tmp/work/x1_alerts_seed{s}.parquet'); A=A[(A.part=='t')]
    for (m,bud),g in A.groupby(['set','budget']):
        g=g[['unit','t']].drop_duplicates()
        for T in 'SEL':
            for job in (False,True):
                if job and T=='L': continue
                q=x.assign(S=x[T]); 
                if not job: q['a']=0.
                for lead in (5,15,30,60):
                    e=jc.evidence(g,q,N,jc.Window(late=lead)); R.append(dict(seed=s,model=m,budget=bud,clock=T,job=job,lead=lead,hits=e['hits'],expected=e['expected'],n=q.inc.nunique()))
R=pd.DataFrame(R); R.to_csv('/tmp/work/s8_three_clocks.csv',index=False)
M=R.groupby(['model','budget','clock','job','lead'])[['hits','expected']].mean().reset_index()
for bud in (1.0,5.0):
    print('budget',bud); print(M[M.budget==bud].assign(c=lambda z: z.hits.round(1).astype(str)+' ('+z.expected.round(1).astype(str)+')').pivot_table(index=['model','clock','job'],columns='lead',values='c',aggfunc='first').to_string())
