"""FRESCO, one system (suffix _S = Stampede, _C = Conte, none = Anvil), month by month: job table, samples per job and host, alerts of the
sample-based rules of addendum J (section K). Archives are read into memory and not stored. usage: j0_fresco.py S PART PARTS"""
import sys, os, io, json, time, zipfile, urllib.request, subprocess, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
from numba import njit
TAG,PART,PARTS=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); OUT='/tmp/work/fresco/'
arch=[x['name'][:-4] for x in json.load(open('/tmp/ext/archives.json'))]; months=[m for m in arch if ((m<'2018-05') if TAG in 'SC' else (m>='2022'))]; URL='https://www.frescodata.xyz/api/bulk-download/archives/download-archive?name='
num=lambda c: pc.cast(pc.replace_substring_regex(pc.cast(c,pa.string()),r'[^0-9]',''),pa.int64())
def ts(c):
    if pa.types.is_timestamp(c.type): return pc.cast(pc.cast(c,pa.timestamp('s',tz='UTC'),safe=False),pa.int64())
    s=pc.utf8_slice_codeunits(pc.cast(c,pa.string()),0,19); return pc.cast(pc.strptime(pc.replace_substring(s,'T',' '),'%Y-%m-%d %H:%M:%S','s'),pa.int64())
ALL=['time','submit_time','start_time','end_time','timelimit','nhosts','ncores','queue','host','jid','exitcode','username','value_cpuuser','value_memused','value_memused_minus_diskcache','value_nfs','value_block']
def read(z,f):
    t=pq.read_table(io.BytesIO(z.read(f))); 
    if not t.num_rows: return None
    f8=lambda n: pc.cast(t[n],pa.float32(),safe=False) if n in t.column_names and not pa.types.is_null(t[n].type) else pa.chunked_array([pa.nulls(t.num_rows,pa.float32())])
    return pa.table(dict(t=ts(t['time']),sub=ts(t['submit_time']),a=ts(t['start_time']),e=ts(t['end_time']),lim=f8('timelimit'),nh=f8('nhosts'),nc=f8('ncores'),q=pc.cast(t['queue'],pa.string()),host=num(t['host']),jid=num(t['jid']),st=pc.cast(t['exitcode'],pa.string()),user=num(t['username']),cpu=f8('value_cpuuser'),memc=f8('value_memused'),mem=f8('value_memused_minus_diskcache'),nfs=f8('value_nfs'),blk=f8('value_block')))
@njit
def thin(h,t,ok):
    '''rows sorted by host and time; silent for 60 minutes after an alert'''
    out=np.zeros(len(t),np.bool_); lh=-1; until=-1
    for i in range(len(t)):
        if h[i]!=lh: lh=h[i]; until=-1
        if ok[i] and t[i]>=until: out[i]=True; until=t[i]+3600
    return out
def month(m):
    p=f'{OUT}{TAG}_{m}'
    if os.path.exists(p+'_alerts.parquet'): return
    w=time.time(); raw=subprocess.run(['curl','-sSL','--retry','4','-m','600',URL+m+'.zip'],capture_output=True,check=True).stdout; z=zipfile.ZipFile(io.BytesIO(raw)); fs=sorted(x.filename for x in z.infolist() if x.filename.endswith('.parquet') and (f'_{TAG}.' in x.filename if TAG in 'SC' else '_' not in x.filename))
    if not fs: print(m,'no files',flush=True); return
    T=[y for y in (read(z,f) for f in fs) if y is not None]; del raw,z
    if not T: print(m,'empty',flush=True); return
    d=pa.concat_tables(T).to_pandas(strings_to_categorical=True); del T; n0=len(d); d=d.sort_values(['host','jid','t'],kind='stable'); d=d[~((d.host==d.host.shift())&(d.jid==d.jid.shift())&(d.t==d.t.shift()))].reset_index(drop=True)
    j=d.drop_duplicates('jid')[['jid','user','q','sub','a','e','lim','nh','nc','st']]; j.to_parquet(p+'_jobs.parquet',index=False)
    d.groupby(['jid','host'],sort=False).agg(first=('t','min'),last=('t','max'),n=('t','size')).reset_index().to_parquet(p+'_jh.parquet',index=False)
    s=d[['host','t']].assign(slot=d.t//600).drop_duplicates(['host','slot']).groupby('slot').size(); s.rename('hosts').reset_index().to_parquet(p+'_slots.parquet',index=False)
    h,jb,t=d.host.values,d.jid.values,d.t.values; c,mm,mc,nf,bl=[d[k].values.astype('f4') for k in ('cpu','mem','memc','nfs','blk')]; N=len(d); same=np.zeros(N,'i4'); k=np.r_[True,(h[1:]!=h[:-1])|(jb[1:]!=jb[:-1])]; pos=np.arange(N)-np.maximum.accumulate(np.where(k,np.arange(N),0))
    def lag(v,i): o=np.full(N,np.nan,'f4'); o[i:]=v[:-i]; o[pos<i]=np.nan; return o
    dt=lambda i: np.where(pos>=i,t-np.r_[np.zeros(i,t.dtype),t[:-i]],10**9); R={}
    with np.errstate(all='ignore'):
        for x in (12,14,15,15.5): R[f'mem>={x}']=mm>=x
        for x in (15,15.5,15.8): R[f'memcache>={x}']=mc>=x
        g=mm-lag(mm,3); ok=dt(3)<=2100
        for x in (2,4,8): R[f'memgrow>={x}']=(g>=x)&ok
        b=(lag(c,1)+lag(c,2)+lag(c,3))/3>=50
        for x in (1,5,20): R[f'cpudrop<={x}']=b&(c<=x)&(dt(3)<=2700)
        for q in (3,6,18):
            r=c<=1
            low=r.copy(); 
            for i in range(1,q): low&=np.r_[np.zeros(i,bool),r[:-i]]&(pos>=i)
            R[f'cpustall{q}']=low&(dt(q-1)<=(q-1)*600+900)
        for x in (1e4,1e5,1e6): R[f'nfs>={x:.0e}']=nf>=x
        for x in (.005,.02,.05): R[f'block>={x}']=bl>=x
        G=d[['jid','t','cpu','mem']].groupby(['jid','t']); cnt=G.cpu.transform('size').values>=3
        if cnt.any():
            u=d.loc[cnt,['jid','t','cpu','mem']]; md=u.groupby(['jid','t'])[['cpu','mem']].transform('median'); dc=np.zeros(N,'f4'); dm=np.zeros(N,'f4'); dc[cnt]=np.abs(u.cpu.values-md.cpu.values); dm[cnt]=np.abs(u.mem.values-md.mem.values)
            for x in (30,60): R[f'cpudev>={x}']=dc>=x
            for x in (2,5): R[f'memdev>={x}']=dm>=x
    o=np.lexsort((t,h)); ho,to=h[o],t[o]; A=[]
    for r,v in R.items(): i=o[thin(ho,to,v[o])]; A.append(pd.DataFrame(dict(rule=r,t=t[i],unit=h[i].astype('i4'),job=jb[i])))
    A=pd.concat(A); A['rule']=A.rule.astype('category'); A.to_parquet(p+'_alerts.parquet',index=False); print(m,'files',len(fs),'rows',n0,'jobs',len(j),'hosts',d.host.nunique(),'node-fail jobs',int((j.st=='NODE_FAIL').sum()),'alerts',len(A),round(time.time()-w),'s',flush=True)
for m in months[PART::PARTS]:
    try: month(m)
    except Exception as x: print(m,'FAILED',type(x).__name__,str(x)[:200],flush=True)
