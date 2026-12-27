"""Independent check of clock S (last heartbeat of the node) with a second, out-of-band source: node power read by the service processor (IPMI total_power, every 20 s).
For every lost node (s7_losses: heartbeat silent, boot time changed) in one month keep the power samples from 90 min before to 90 min after the last heartbeat.
usage: p1_power.py MONTH"""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
m=sys.argv[1]; f=f'/tmp/work/powraw/{m}/year_month={m}/plugin=ipmi_pub/metric=total_power/a_0.parquet'
l=pd.read_parquet('/tmp/work/s7_losses.parquet').reset_index(names='uid'); l=l[l.m==m]
b=pd.read_parquet('/tmp/work/s3_base.parquet'); b=b[(b.month==m)&b.S.notna()]
w=pd.concat([l[['uid','node','last']].rename(columns={'last':'S'}).assign(kind='loss'),b[['i','node','S']].rename(columns={'i':'uid'}).assign(kind='job')]).drop_duplicates(['kind','uid']); w=w[w.node.notna()]; w['node']=w.node.astype(int)
by={n:x for n,x in w.groupby('node')}; p=pq.ParquetFile(f); out=[]
for g in range(p.metadata.num_row_groups):
    d=p.read_row_group(g); n=np.array(d['node'].to_numpy(zero_copy_only=False)).astype(int) if False else pd.to_numeric(d['node'].to_pandas()).values; t=d['timestamp'].cast('int64').to_numpy()/1000; v=d['value'].to_numpy()
    for k in np.intersect1d(np.unique(n),list(by)):
        s=n==k; tt,vv=t[s],v[s]
        for r in by[k].itertuples():
            q=(tt>=r.S-5400)&(tt<=r.S+5400)
            if q.any(): out.append(pd.DataFrame(dict(kind=r.kind,uid=r.uid,node=k,S=r.S,t=tt[q],p=vv[q])))
o=pd.concat(out).drop_duplicates(['kind','uid','t']).sort_values(['kind','uid','t']); o.to_parquet(f'/tmp/work/p1_{m}.parquet'); print(m,len(w),'wanted',o.groupby('kind').uid.nunique().to_dict(),'with power samples')
