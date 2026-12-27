"""Addendum M: half-hourly usage features per host and job on Stampede, one file per month (values as 16-bit floats).
usage: m0_features.py PART PARTS"""
import sys, os; PART,PARTS=int(sys.argv[1]),int(sys.argv[2])
src=open('/tmp/work/code/j0_fresco.py').read(); src=src[:src.index("@njit\ndef thin")]; sys.argv=['x','S',str(PART),str(PARTS)]; exec(compile(src,'j0','exec'))
OUT='/tmp/work/fresco/feat/'; os.makedirs(OUT,exist_ok=True)
def month(m):
    p=f'{OUT}{m}.parquet'
    if os.path.exists(p): return
    w=time.time(); raw=subprocess.run(['curl','-sSL','--retry','4','-m','600',URL+m+'.zip'],capture_output=True,check=True).stdout; z=zipfile.ZipFile(io.BytesIO(raw)); fs=sorted(x.filename for x in z.infolist() if x.filename.endswith('.parquet') and '_S.' in x.filename)
    T=[y.select(['t','host','jid','cpu','memc','mem','nfs','blk']) for y in (read(z,f) for f in fs) if y is not None]; del raw,z
    if not T: print(m,'empty',flush=True); return
    d=pa.concat_tables(T).to_pandas(); del T; d=d.sort_values(['host','jid','t'],kind='stable'); d=d[~((d.host==d.host.shift())&(d.jid==d.jid.shift())&(d.t==d.t.shift()))].reset_index(drop=True)
    h,j,t=d.host.values,d.jid.values,d.t.values; N=len(d); c,mm,mc,nf,bl=[d[k].values.astype('f4') for k in ('cpu','mem','memc','nfs','blk')]; k=np.r_[True,(h[1:]!=h[:-1])|(j[1:]!=j[:-1])]; pos=np.arange(N)-np.maximum.accumulate(np.where(k,np.arange(N),0))
    def lag(v,i,far): o=np.full(N,np.nan,'f4'); o[i:]=v[:-i]; dt=np.r_[np.zeros(i,t.dtype),t[i:]-t[:-i]]; o[(pos<i)|(dt>far)]=np.nan; return o
    use=(t//600)%3==0; F=dict(cpu=c,mem=mm,memc=mc,nfs=np.log1p(np.maximum(nf,0)),blk=np.log1p(np.maximum(bl,0)*1000))
    F['dm30']=mm-lag(mm,3,2100); F['dm60']=mm-lag(mm,6,3900)
    import warnings; warnings.simplefilter('ignore'); C=np.stack([c]+[lag(c,i,600*i+300) for i in range(1,7)]); F['cpumean']=np.nanmean(C,0); F['cpumin']=np.nanmin(C,0); del C
    g=pd.Series(mm).fillna(-1).groupby(np.cumsum(k)).cummax().values.astype('f4'); F['mempeak']=np.where(g<0,np.nan,g)
    q=d.loc[use,['jid','cpu','mem']].assign(slot=t[use]//600); G=q.groupby(['jid','slot'],sort=False); n=G.cpu.transform('size').values; b=n>=3; dc=np.full(len(q),np.nan,'f4'); dm=dc.copy()
    if b.any(): v=q[b]; md=v.groupby(['jid','slot'],sort=False)[['cpu','mem']].transform('median'); dc[b]=v.cpu.values-md.cpu.values; dm[b]=v.mem.values-md.mem.values
    o=dict(t=t[use].astype('i8'),host=h[use].astype('i4'),jid=j[use]); o.update({x:v[use].astype('f2') for x,v in F.items()}); o['cpudev']=dc.astype('f2'); o['memdev']=dm.astype('f2')
    r=pd.DataFrame(o); r=r.sort_values(['t','host'],kind='stable'); pq.write_table(pa.Table.from_pandas(r,preserve_index=False),p+'.t',compression='zstd',compression_level=3); os.replace(p+'.t',p); print(m,'rows',N,'kept',len(r),round(os.path.getsize(p)/1e6),'MB',round(time.time()-w),'s',flush=True)
for m in months[PART::PARTS]:
    try: month(m)
    except Exception as x: print(m,'FAILED',type(x).__name__,str(x)[:200],flush=True)
