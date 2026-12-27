"""Addendum V, step 5 (Marconi100): the same question with node sensors every 15 minutes; four-month blocks left out in turn. usage: z5_when_m100.py rows|fit"""
import sys, glob, time, os, tarfile, io; MODE=sys.argv[1]; sys.path.insert(0,'/mnt/project-files/paper2/code'); from z_when import *; from settings import read; O='/tmp/work/when_m100/'; os.makedirs(O,exist_ok=True); T0=time.time(); say=lambda *x: print(*x,round(time.time()-T0),flush=True); C=__import__('json').load(open('/tmp/replay/work/rep/cols.json'))
if MODE=='rows':
    import pyarrow.parquet as pq; sys.path.insert(0,'/tmp/work/code'); from common import nodes; rng=np.random.default_rng(0); NC=20
    L=read('marconi100_losses'); L['S']=L.S_node; L=L[L.S-L.a>=3*3600].reset_index(drop=True); J=read('marconi100_job_rows'); blk=lambda s: ((pd.to_datetime(np.asarray(s,float),unit='s').year-1970)*12+pd.to_datetime(np.asarray(s,float),unit='s').month-1)//4
    L['part']=np.asarray(blk(L.S)); B=pd.concat([read('marconi100_losses')[['unit','a','job']],read('marconi100_lost_node_jobs')[['unit','a','job']]]); lost=pd.MultiIndex.from_frame(B[['unit','a']]); J=J[J.e-J.a>=3*3600]; J=J[~pd.MultiIndex.from_frame(J[['unit','a']]).isin(lost)&~J.job.isin(B.job)]; J['pa'],J['pe']=np.asarray(blk(J.a)),np.asarray(blk(J.e)); J=J[J.pa==J.pe]; out=[]
    for b,X in L.groupby('part'):
        c=J[J.pa==b].sort_values('nodes'); n,age=c.nodes.values,(c.e-c.a).values
        for r in X.itertuples():
            lo,hi=np.searchsorted(n,r.nodes/2,'left'),np.searchsorted(n,r.nodes*2,'right')
            if hi<=lo: continue
            i=np.unique(rng.integers(lo,hi,4000)); i=i[age[i]>=r.S-r.a]; i=rng.permutation(i)[:NC]; out.append(pd.DataFrame(dict(id=r.Index,unit=c.unit.values[i],job=c.job.values[i],a=c.a.values[i].astype(float),S=c.a.values[i]+r.S-r.a)))
    Q=pd.concat(out,ignore_index=True); A=pd.concat([L.assign(kind='loss',id=L.index)[['kind','id','inc','unit','job','a','S','nodes','part']],Q.assign(kind='loss_ctl')],ignore_index=True); s=A.kind=='loss_ctl'; A.loc[s,['inc','nodes','part']]=L[['inc','nodes','part']].reindex(A.id[s]).values; A['pid']=np.arange(len(A)); A['seg']=A.pid; A.to_parquet(O+'m_pairs.parquet'); say('lost pairs',len(L),'incidents',L.inc.nunique(),'controls',len(Q)); say(A[~s].groupby('part').inc.agg(['size','nunique']).T.to_string())
    ix=lambda *k: [i for i,c in enumerate(C) if any(c.startswith(q) for q in k)]; av=lambda s: [C.index(x+'_avg') for x in s]; fan=[i for i,c in enumerate(C) if c.startswith('fan') and c!='fan_disk_power_avg']; dim=ix('dimm'); core=[i for i,c in enumerate(C) if 'core_temp' in c and c.startswith('gpu')]; mem=[i for i,c in enumerate(C) if 'mem_temp' in c and c.startswith('gpu')]; card=ix('gv100')
    import warnings; warnings.simplefilter('ignore'); mean=lambda x,i: np.nanmean(x[:,i],1); spread=lambda x,i: np.nanmax(x[:,i],1)-np.nanmin(x[:,i],1); one=lambda x,n: x[:,C.index(n)]
    def series(x): return np.stack([one(x,'total_power_avg'),one(x,'total_power_std'),one(x,'total_power_min'),one(x,'total_power_max'),one(x,'ambient_avg'),mean(x,dim),spread(x,dim),mean(x,fan),spread(x,fan),mean(x,core),spread(x,core),mean(x,mem),one(x,'p0_power_avg'),one(x,'p1_power_avg'),one(x,'p0_mem_power_avg')+one(x,'p1_mem_power_avg'),one(x,'p0_io_power_avg')+one(x,'p1_io_power_avg'),mean(x,av(['p0_vdd_temp','p1_vdd_temp'])),one(x,'pcie_avg'),one(x,'ps0_input_power_avg')-one(x,'ps1_input_power_avg'),mean(x,av(['ps0_output_volta','ps1_output_volta'])),mean(x,card)],1).astype('f4')
    G={int(nodes[u]):x for u,x in A.groupby('unit')}; key,ln,TT,XX=[],[],[],[]
    for f in sorted(glob.glob('/tmp/replay/work/all/*.tar')):
        with tarfile.open(f) as tf:
            for mb in tf:
                b=os.path.basename(mb.name)
                if not b.endswith('.parquet') or not b[:-8].isdigit() or int(b[:-8]) not in G: continue
                raw=tf.extractfile(mb).read(); have=set(pq.ParquetFile(io.BytesIO(raw)).schema_arrow.names); d=pq.read_table(io.BytesIO(raw),columns=['timestamp']+[c for c in C if c in have]).to_pandas().sort_values('timestamp'); t=d.timestamp.astype('datetime64[s, UTC]').astype('int64').values+900; x=series(d.reindex(columns=C).values.astype('f4'))   # a slot is known at its end
                for r in G[int(b[:-8])].itertuples():
                    i,j=np.searchsorted(t,max(r.a,r.S-3*86400)+900,'left'),np.searchsorted(t,r.S,'right')   # slots fully inside the job, at most three days before
                    if j>i: key.append(r.pid); ln.append(j-i); TT.append(t[i:j]); XX.append(x[i:j])
    o=np.argsort(key); ln=np.array(ln)[o]; en=np.cumsum(ln); np.savez(O+'m_series.npz',key=np.array(key)[o],st=en-ln,en=en,t=np.concatenate([TT[i] for i in o]),X=np.concatenate([XX[i] for i in o])); say('pairs with sensors',len(key),'rows',int(en[-1]))
else:
    A=pd.read_parquet(O+'m_pairs.parquet'); z=np.load(O+'m_series.npz'); key,st,en,t,X=[z[k] for k in ('key','st','en','t','X')]; ok=np.isfinite(X).mean(0); say('share of finite values',ok.round(2).tolist())
    sd=np.array([np.nanmedian([np.nanstd(X[a:b,c]) for a,b in zip(st[::50],en[::50]) if b-a>12]) for c in range(X.shape[1])]); FL=.25*np.where(np.isfinite(sd)&(sd>0),sd,1.); say('floors',FL.round(3).tolist()); F=changes(X,t,st,en,FL,np.array([2,4,8]),np.array([2100.,3900.,7500.]))
    W=table(A,key,st,en,t,code=lambda A:A.pid.values); m=A.set_index('pid'); W['part']=m.part.reindex(W.pid).values.astype(int); rng=np.random.default_rng(0); S=[]; P=sorted(W.part.unique()); say('rows',len(W),'blocks',P)
    for s in (0,1,2):
        q=np.full(len(W),np.nan)
        for b in P: k=(W.part==b).values; V=weights(W[~k],A,s); q[k]=tree(F,V,s).predict_proba(F[W.row.values[k]])[:,1]
        S.append(compare(when(W,q),A)); say('seed',s)
    o,g=summary(S,rng); o.update(system='Marconi100',design='four-month blocks in turn',model='trees'); g.to_csv(O+'m_incidents.csv'); pd.DataFrame([o]).to_csv(O+'v_m100.csv',index=False); say(o); x=S[0].assign(part=m.part.reindex(S[0].index).values if False else A[A.kind=='loss'].set_index('id').part.reindex(S[0].id).values); print(x.assign(d=x.when-x.age).groupby(['part','inc'])[['when','age','d']].mean().groupby('part').agg(['mean','size']).round(3).to_string())
