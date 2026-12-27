"""Marconi100, next-job test with a fairer control: other job starts on the same node (2 to 14 days away, not within 24 h of an interruption on that node), because a node must be healthy to receive a job. before = bad snapshot in the 24 h before the start; during = first bad snapshot while running, at least 15 min before the loss (control jobs: same run time as the interrupted job, only jobs that ran that long)."""
import sys,json,glob; sys.path.insert(0,'/tmp/work/code'); import numpy as np, pandas as pd
B=np.load('/tmp/work/raw_state.npy',mmap_mode='r'); t0=int(np.load('/tmp/pkg/repo/results/cache_main.npz')['t0']); b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); F=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); F=F[F.node<B.shape[0]]
J=pd.DataFrame(dict(u=F.i.values,hw=F.node.values,inc=b.inc.reindex(F.i).values,a=b.a.reindex(F.i).values.astype(float),e=b.e.reindex(F.i).values.astype(float),sil=F.sil.values)); J['S']=np.where(J.sil.notna(),J.e+J.sil*60,J.e); J=J[J.S>J.a]
L=pd.concat([pd.read_parquet(f,columns=['node','a','e','state','job']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(['node','a','e','job']); L=L[L.node.isin(J.hw.unique())]; D={n:x.sort_values('a') for n,x in L.groupby('node')}; print('job rows on these nodes',len(L))
rng=np.random.default_rng(0)
def run(back,X=900.):
    out=[]
    for u,h,a,S,c in J[['u','hw','a','S','inc']].itertuples(index=False):
        s=(np.flatnonzero(B[int(h)]>0)+t0)*900.; k=J.S.values[J.hw.values==h]; look=lambda a,S:((lambda bb:(bb,(not bb) and np.searchsorted(s,S-X,'right')>np.searchsorted(s,a,'left') and S-X>a))(np.searchsorted(s,a,'left')>np.searchsorted(s,a-back,'left'))); o=look(a,S)
        x=D.get(h); d=np.abs(x.a.values-a); m=(d>=2*86400)&(d<=14*86400); q=x[m]; ok=np.array([not ((k>=y-back-86400)&(k<=y+(S-a)+86400)).any() for y in q.a.values],bool) if len(q) else np.zeros(0,bool); q=q[ok]
        if len(q)>60: q=q.sample(60,random_state=int(rng.integers(1e9)))
        cb=[look(y,y+1)[0] for y in q.a.values]; lg=q[(q.e-q.a)>=(S-a)]; cd=[look(y,y+S-a)[1] for y in lg.a.values]; out.append((u,h,c,o[0],o[1],np.mean(cb) if cb else np.nan,np.mean(cd) if cd else np.nan,len(cb),len(cd)))
    return pd.DataFrame(out,columns='u hw inc before during c_before c_during n1 n2'.split())
def rep(R,nm):
    g=R.groupby('u').agg(inc=('inc','first'),before=('before','max'),during=('during','max'),c_before=('c_before','max'),c_during=('c_during','max')); g.loc[g.before,'during']=False; p=[]
    for a,c in (('before','c_before'),('during','c_during')):
        q=g[g[c].notna()]; I=q.groupby('inc')[[a,c]].mean(); d=(I[a]-I[c]).values; bt=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(2000)]; p.append(f'{a} {I[a].mean():.3f} (control {I[c].mean():.3f}) excess {d.mean():+.3f} [{np.quantile(bt,.025):+.3f} to {np.quantile(bt,.975):+.3f}], {len(I)} incidents')
    print(nm,'| jobs',len(g),'before',int(g.before.sum()),'during',int(g.during.sum()),'|',' ; '.join(p))
R=run(86400.); rep(R,'24 h before'); sz=J.groupby('inc').u.nunique(); rep(R[R.inc.isin(sz[sz<=2].index)],'  incidents with at most 2 jobs'); rep(run(7*86400.),'7 days before'); rep(run(3*3600.),'3 h before')
