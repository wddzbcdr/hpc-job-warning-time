"""How much lead does one checkpoint need, by job size? C(n) = phi * memory(n) / bandwidth(n); bandwidth(n) = min(per-node or per-I/O-node limit * n, file system limit) with the whole file system free for this job (so C is a lower bound).
Numbers of the systems: Theta 192+16 GB per node, Lustre 172 GB/s write (ALCF workshop 2019); Mira 16 GB per node, 1 I/O node per 128 nodes with a 4 GB/s link, mira-fs0 240 GB/s (ALCF); Marconi100 256+64 GB per node, node-local NVMe or shared storage given as parameter.
For each lead X: share of incidents and of node-hours lost that a perfect warning X minutes before the loss saves if the checkpoint must finish within X."""
import numpy as np, pandas as pd
m=pd.read_parquet('/tmp/alcf/red/interrupted.parquet'); M=pd.DataFrame(dict(n=m.NODES_USED,R=((m.t-m.START_TIMESTAMP).dt.total_seconds()/60).clip(lower=0),inc=m.inc))
t=pd.read_parquet('/tmp/alcf/red/theta_fail.parquet'); t=t[t.j>=0].sort_values('S').drop_duplicates('j'); H=pd.DataFrame(dict(n=t.NODES_USED,R=t.run.clip(lower=0),inc=t.inc)); 
b=pd.read_parquet('/tmp/work/s3_base.parquet'); P=pd.DataFrame(dict(n=b.nraw.clip(lower=1),R=((b.S.fillna(b.e)-b.a)/60).clip(lower=0),inc=b.inc))
S={'Mira':(M,16,lambda n:np.minimum(np.ceil(n/128)*4,240.)),'Theta':(H,208,lambda n:np.minimum(n*1.,172.)),'Marconi100, 2 GB/s per node':(P,320,lambda n:n*2.),'Marconi100, 50 GB/s shared':(P,320,lambda n:np.minimum(n*2.,50.))}
XS=(1,2,5,10,15,20,30,45,60,90,120); out=[]
for k,(q,mem,bw) in S.items():
    q=q[q.R.notna()]; n=q.n.values.astype(float); R=q.R.values; tot=(n*R).sum()
    for phi in (.1,.3,1.):
        C=phi*mem*n/bw(n)/60
        for X in XS:
            ok=(R>X)&(C<=X); f=pd.Series(ok).groupby(q.inc.values).mean(); g=pd.Series(R>X).groupby(q.inc.values).mean(); out.append(dict(system=k,phi=phi,lead=X,inc=f.mean(),inc_any=g.mean(),loss=(n*np.where(ok,R-X,0)).sum()/tot,loss_any=(n*np.where(R>X,R-X,0)).sum()/tot))
        w=n*R; o=np.argsort(C); cw=np.cumsum(w[o])/w.sum(); print(f'{k:30s} phi {phi}: checkpoint time median {np.median(C):.1f} min, 90% {np.quantile(C,.9):.1f}, max {C.max():.1f}; weighted by loss: 50% {C[o][np.searchsorted(cw,.5)]:.1f}, 90% {C[o][np.searchsorted(cw,.9)]:.1f}')
O=pd.DataFrame(out); O.to_parquet('/tmp/work/v1_lead.parquet'); pd.set_option('display.width',220)
for v in ('loss','inc'): print(v); print((O.pivot_table(index=['system','phi'],columns='lead',values=v)*100).round(0).to_string())
print('without the checkpoint time'); print((O[O.phi==1].pivot_table(index='system',columns='lead',values='loss_any')*100).round(0).to_string())
