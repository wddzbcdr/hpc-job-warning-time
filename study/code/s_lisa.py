"""SURF Lisa: when did the node really stop, and when did Slurm end the job? (addendum H, frozen before looking)
Step 1 reduces the 30-second telemetry to silences per node; step 2 matches node-failure jobs."""
import glob, re, sys, numpy as np, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
def silences(f):
    t=pq.read_table(f,columns=['node','ts','up','node_time_seconds','node_boot_time_seconds']).to_pandas(); t['node']=t.node.astype(str); out=[]; cov=[]; bins=[]
    for n,g in t.groupby('node'):
        g=g.sort_values('ts'); alive=g[g.node_time_seconds.notna()&(g.up!=0)]; s=alive.ts.values/1000.; b=alive.node_boot_time_seconds.values
        if len(s)<2: continue
        d=np.diff(s); i=np.flatnonzero(d>=300-1e-6); out+=[(n,s[k],s[k+1],b[k],b[k+1]) for k in i]; out.append((n,s[-1],np.inf,b[-1],np.nan)); cov.append((n,s[0],s[-1],len(s))); bins.append(pd.DataFrame(dict(node=n,slot=np.unique((s//300).astype('i8')))))
    return pd.DataFrame(out,columns='node last back boot0 boot1'.split()),pd.DataFrame(cov,columns='node first last n'.split()),pd.concat(bins)
if __name__=='__main__':
    fs=sorted(glob.glob('/tmp/lisa/red/*.parquet')); print('parts',len(fs))
    with Pool(3) as p: r=p.map(silences,fs,chunksize=4)
    pd.concat([x[0] for x in r]).to_parquet('/tmp/lisa/silences.parquet'); pd.concat([x[1] for x in r]).to_parquet('/tmp/lisa/coverage.parquet'); b=pd.concat([x[2] for x in r]).drop_duplicates(); b.groupby('slot').node.nunique().to_frame('nodes').to_parquet('/tmp/lisa/nodes_per_slot.parquet'); print('done')
