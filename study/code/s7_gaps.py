"""All nodes, one month: gaps longer than 5 min in the one-minute heartbeat (Ganglia boottime), with the boot time before and after. usage: s7_gaps.py YY-MM"""
import sys, glob, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, time
m=sys.argv[1]; t0=time.time(); f=glob.glob(f"/tmp/work/sysraw/{m}/**/metric=boottime/a_0.parquet",recursive=True)[0]; p=pq.ParquetFile(f,read_dictionary=["node"]); last={}; A=[]
for i in range(p.metadata.num_row_groups):
    t=p.read_row_group(i,columns=["timestamp","value","node"]); d=t["node"].combine_chunks(); d=d.chunk(0) if isinstance(d,pa.ChunkedArray) else d
    lut=np.array([int(x) if str(x).isdigit() else -1 for x in d.dictionary.to_pylist()],'i4'); n=lut[d.indices.to_numpy(zero_copy_only=False)]
    ts=(t["timestamp"].cast(pa.int64()).combine_chunks().to_numpy(zero_copy_only=False)/1000); ts=ts/1000 if np.nanmedian(ts)>1e11 else ts
    A.append((n.astype('i2'),ts.astype('f8'),np.asarray(t["value"].combine_chunks().to_numpy(zero_copy_only=False),'f8')))
n=np.concatenate([a[0] for a in A]); t=np.concatenate([a[1] for a in A]); v=np.concatenate([a[2] for a in A]); del A; o=np.lexsort((t,n)); n,t,v=n[o],t[o],v[o]; k=n>=0; n,t,v=n[k],t[k],v[k]
d=np.diff(t); same=n[1:]==n[:-1]; g=np.flatnonzero(same&(d>300)); G=pd.DataFrame(dict(node=n[g],last=t[g],next=t[g+1],b0=v[g],b1=v[g+1])); r=np.flatnonzero(same&(d<=300)&(np.abs(v[1:]-v[:-1])>60)); Rb=pd.DataFrame(dict(node=n[r],last=t[r],next=t[r+1],b0=v[r],b1=v[r+1]))
e=np.flatnonzero(np.r_[True,n[1:]!=n[:-1]]); E=pd.DataFrame(dict(node=n[e],first=t[e],vf=v[e],end=t[np.r_[e[1:]-1,len(t)-1]],vl=v[np.r_[e[1:]-1,len(t)-1]]))
G.to_parquet(f"/tmp/work/gaps_{m}.parquet"); Rb.to_parquet(f"/tmp/work/gapsreb_{m}.parquet"); E.to_parquet(f"/tmp/work/gapsedge_{m}.parquet"); print(m,'rows',len(t),'nodes',len(E),'median step',np.median(d[same]),'gaps',len(G),'reboots inside short steps',len(Rb),round(time.time()-t0),'s',flush=True)
