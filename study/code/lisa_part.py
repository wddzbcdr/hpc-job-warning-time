import urllib.request, struct, json, sys, zlib, io, time
import pyarrow.parquet as pq
def fetch(ix,k,tries=4):
    e=ix['entries'][k]
    for a in range(tries):
        try:
            r=urllib.request.Request(ix['url'],headers={'Range':f"bytes={e['off']}-{e['off']+e['csz']+600}"}); b=urllib.request.urlopen(r,timeout=300).read(); break
        except Exception as x:
            if a==tries-1: raise
            time.sleep(4*(a+1))
    assert b[:4]==b'PK\x03\x04'; nl,el=struct.unpack('<HH',b[26:30]); s=30+nl+el
    return zlib.decompressobj(-15).decompress(b[s:s+e['csz']]) if e['method']==8 else b[s:s+e['csz']]
if __name__=='__main__':
    ix=json.load(open(sys.argv[1])); t=time.time(); raw=fetch(ix,int(sys.argv[2])); print('sec',round(time.time()-t,1),len(raw)); f=pq.ParquetFile(io.BytesIO(raw)); print(f.metadata.num_rows,f.metadata.num_row_groups); print([ (x.name,str(x.type)) for x in f.schema_arrow])
