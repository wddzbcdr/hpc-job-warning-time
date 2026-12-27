"""Philly: per-minute CPU readings of all servers as one array (minutes x machines); NaN where the server was offline or missing."""
import sys, time, numpy as np, pyarrow as pa, pyarrow.csv as pc, pyarrow.compute as c, json
t0=int(np.datetime64('2017-08-01','m').astype('int64')); N=170*1440; M=1200; A=np.full((N,M),np.nan,'f2'); seen=np.zeros((N,M),bool); w=time.time(); n=0; tz={}
r=pc.open_csv(sys.stdin.buffer,read_options=pc.ReadOptions(block_size=1<<26),convert_options=pc.ConvertOptions(column_types={'time':pa.string(),'machine_id':pa.string(),'cpu_util':pa.string()}))
for b in r:
    z=c.utf8_slice_codeunits(b[0],20,23); k=(c.cast(c.strptime(c.utf8_slice_codeunits(b[0],0,19),'%Y-%m-%d %H:%M:%S','s'),pa.int64()).to_numpy(zero_copy_only=False)//60-t0).astype('i8'); k+=np.where(c.equal(z,'PST').to_numpy(zero_copy_only=False),480,420); m=c.cast(c.utf8_slice_codeunits(b[1],1),pa.int32()).to_numpy(zero_copy_only=False)
    v=c.cast(c.if_else(c.match_substring_regex(b[2],r'^[0-9.eE+-]+$'),b[2],None),pa.float32()).to_numpy(zero_copy_only=False); ok=(k>=0)&(k<N)&(m<M); A[k[ok],m[ok]]=v[ok]; seen[k[ok],m[ok]]=True; n+=len(k)
    for x in c.value_counts(z).to_pylist(): tz[x['values']]=tz.get(x['values'],0)+x['counts']
u=np.flatnonzero(seen.any(0)); np.savez_compressed('/tmp/ext/philly_cpu.npz',A=A[:,u],seen=np.packbits(seen[:,u],axis=0),machines=u,t0=t0); print('rows',n,'machines',len(u),'minutes',int(seen.any(1).sum()),'time zones',tz,round(time.time()-w),'s')
