"""Marconi100 15-minute release (doi 10.5281/zenodo.7541722): fetch one rack archive, keep timestamp, label and the 64 sensor statistics of the replay, write a small archive with the same member names, delete the download."""
import sys, os, io, json, tarfile, subprocess, time, pyarrow.parquet as pq
C=json.load(open('/tmp/replay/work/rep/cols.json'))
for r in sys.argv[1:]:
    out=f'/tmp/replay/work/all/{r}.tar'
    if os.path.exists(out): continue
    try: os.close(os.open(f'/tmp/replay/dl/{r}.lock',os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    t=time.time(); src=f'/tmp/replay/dl/{r}.tar'
    for k in range(5):
        q=subprocess.run(['curl','-sS','-L','--retry','6','--retry-delay','8','-C','-','-o',src,f'https://zenodo.org/records/7541722/files/{r}.tar?download=1'])
        try:
            with tarfile.open(src) as tf: n=len(tf.getmembers())
            break
        except Exception as e: print(r,'retry',k,repr(e)[:80],flush=True); time.sleep(20)
    a=time.time(); m0=0
    with tarfile.open(src) as tf, tarfile.open(out+'.part','w') as to:
        for m in tf:
            if not m.name.endswith('.parquet'): continue
            b=io.BytesIO(tf.extractfile(m).read()); have=set(pq.ParquetFile(b).schema_arrow.names); d=pq.read_table(b,columns=['timestamp','value']+[c for c in C if c in have]); o=io.BytesIO(); pq.write_table(d,o,compression='zstd'); i=tarfile.TarInfo(m.name); i.size=o.tell(); o.seek(0); to.addfile(i,o); m0+=1
    os.rename(out+'.part',out); s=os.path.getsize(src); os.remove(src); print(r,m0,'nodes',round(s/1e6),'MB ->',round(os.path.getsize(out)/1e6),'MB; download',round(a-t),'s, reduce',round(time.time()-a),'s',flush=True)
