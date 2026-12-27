"""Common inputs of the learned models (addendum I). usage: l0_inputs.py mira|theta
Writes events (hour, unit, message, fatal), the job on every unit at every full hour, and the losses with unit numbers."""
import sys, numpy as np, pandas as pd, contextlib, io, json
from numba import njit
SYS=sys.argv[1]; O=f'/tmp/work/learn/{SYS}_'; meta=json.load(open(f'/tmp/work/x2_{SYS}_meta.json')); L=pd.read_parquet(f'/tmp/work/x2_{SYS}_losses.parquet').drop_duplicates(['a','E','nodes']).sort_values('S').reset_index(drop=True)
if SYS=='mira':
    with contextlib.redirect_stdout(io.StringIO()):
        s=open('/tmp/work/code/m11_value.py').read(); exec(s[:s.index('@njit')])
    base=0.; H=int(meta['t1']//3600)+1; W=pd.read_parquet('/tmp/alcf/red/jobs.parquet',columns=['START_TIMESTAMP','LOCATION','WALLTIME_SECONDS']); wt=W[W.LOCATION.notna()&W.START_TIMESTAMP.notna()].WALLTIME_SECONDS.values[ok]; JT=pd.DataFrame(dict(a=J.a.values,e=J.e.values,nodes=J.NODES_USED.values,wall=wt)); hold=[U[l] for l in J.LOCATION]
    t=np.concatenate([z['t'],z['ft']]); u=np.concatenate([z['b'],z['fb']]).astype('i4'); m=np.concatenate([z['m'],z['fm']]).astype('i4'); f=np.r_[np.zeros(len(z['t']),bool),np.ones(len(z['ft']),bool)]; names=[str(x) for x in z['msgs']]
    un=[str(b) for b in boards]; mid=pd.factorize(np.array([b[:6] for b in un]))[0]; rack=pd.factorize(np.array([b[:3] for b in un]))[0]; NU=len(un); holder=b2m.astype('i4'); NH=len(mpi)
else:
    J=pd.read_parquet('/tmp/alcf/red/theta_jobs.parquet').sort_values('a').reset_index(drop=True); JT=J[['a','e','NODES_USED','WALLTIME_SECONDS']].rename(columns={'NODES_USED':'nodes','WALLTIME_SECONDS':'wall'}); base=float(np.floor(meta['t0']/3600)*3600); H=int((meta['t1']-base)//3600)+1; NU=1152; NH=NU; holder=np.arange(NU,dtype='i4'); mid=np.arange(NU)//16; rack=np.arange(NU)//48
    x=J.LOCATION.astype(str).str.split(',').explode(); q=x.str.partition('-'); lo=pd.to_numeric(q[0],errors='coerce'); hi=pd.to_numeric(q[2].where(q[1]=='-',q[0]),errors='coerce'); ok=(lo.notna()&hi.notna()).values; RG=np.c_[x.index.values[ok],lo.values[ok]//4,hi.values[ok]//4].astype('i8'); hold=None
    N=pd.read_parquet('/tmp/alcf/red/theta_node.parquet',columns=['nid','t','key','fatal']); N=N[(N.nid>=0)&(N.nid<4608)&(N.t>=base-370*86400)&(N.t<=meta['t1'])]; t=N.t.values.astype(float); u=(N.nid.values//4).astype('i4'); m=N.key.cat.codes.values.astype('i4'); f=N.fatal.values>0; names=[str(c) for c in N.key.cat.categories]; L['unit']=L.unit//4
LL=pd.read_parquet(f'/tmp/work/x2_{SYS}_losses.parquet').drop_duplicates(['a','E','nodes']).sort_values('S').reset_index(drop=True); LL['unit']=LL.unit//4 if SYS=='theta' else LL.unit
eh=np.floor((t-base)/3600).astype('i8'); g=eh<H; t,u,m,f,eh=t[g],u[g],m[g],f[g],eh[g]; o=np.argsort(eh,kind='stable'); eh,u,m,f=eh[o],u[o],m[o],f[o]
jat=np.full((H,NH),-1,'i4'); a=JT.a.values-base; e=JT.e.values-base; st=np.zeros((H,NH),'u2')
@njit
def fill_ranges(RG,a,e,jat,st,H):
    for k in range(len(RG)):
        j,l,h=RG[k]; h0=max(0,int(np.ceil(a[j]/3600))); h1=min(H-1,int(np.floor(e[j]/3600))); s=int(np.floor(a[j]/3600))
        for b in range(l,min(h,jat.shape[1]-1)+1):
            if 0<=s<H and st[s,b]<65535: st[s,b]+=1
            for i in range(h0,h1+1): jat[i,b]=j
if hold is not None: RG=np.array([(i,p,p) for i,l in enumerate(hold) for p in l],dtype='i8')
fill_ranges(RG,a,e,jat,st,H); print(SYS,'hours',H,'units',NU,'events',len(eh),'fatal',int(f.sum()),'messages',len(names),'busy share',round((jat>=0).mean(),3),'losses',len(LL))
np.savez(O+'in.npz',eh=eh.astype('i4'),u=u.astype('i2'),m=m.astype('i2'),f=f,jat=jat,st=st,holder=holder,mid=mid.astype('i2'),rack=rack.astype('i2'),names=np.array(names),base=base,H=H,NU=NU,ja=a,je=e,jn=JT.nodes.values.astype(float),jw=JT.wall.values.astype(float)); LL['S0']=LL.S-base; LL['a0']=LL.a-base; LL.to_parquet(O+'losses.parquet')
