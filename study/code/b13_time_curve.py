"""Score of the failing node as a function of time to its last sign of life S, before and after S, up to the first bad label L. Percentile of each single-slot score within all scorable slots of its test block (0.5 = no signal), mean over incidents. Also the share above the alert thresholds of the released targets.
usage: b13_time_curve.py SCORES.npz TAG"""
import sys, json; sys.path.insert(0,'/tmp/work/code'); from common import *
q=np.load(sys.argv[1]); key,Q=q['key'],q['P']; TAG=sys.argv[2]; t_=key%T; b_=block[t_]; close=lambda t:(t+t0+1)*900.; rng=np.random.default_rng(0)
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); F=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); F=F[F.sil.notna()&(F.node<1000)]
G=[]
for x in F.itertuples():
    r=row[x.node]; j=b.loc[x.i]
    if r<0 or j.period!='test period': continue
    S=j.e+x.sil*60; L=j.e+x.lab*60; t=np.arange(int((S-86400)//900-t0),int(L//900-t0)+1); t=t[(t>=0)&(t<T)]; k=int(r)*T+t; p=np.minimum(np.searchsorted(key,k),len(key)-1); m=key[p]==k; G.append(pd.DataFrame(dict(u=x.i,n=x.node,inc=j.inc,p=p[m],d=(close(t[m])-S)/60,toL=(L-close(t[m]))/60)))
G=pd.concat(G).drop_duplicates(['n','p']); G['b']=b_[G.p.values]; G=G[G.b>=153]
for i,s in enumerate('ABC'):
    G[s]=np.nan
    for f in FOLDS:
        v=np.sort(Q[b_==f,i]); m=G.b==f; x=Q[G.p[m].values,i]; G.loc[m,s]=(np.searchsorted(v,x,'left')+np.searchsorted(v,x,'right'))/2/len(v)
G.to_parquet(f'/tmp/work/b13_{TAG}.parquet'); B=[-1440,-720,-360,-180,-90,-60,-45,-30,-15,0,5,10,15,20,30,60]; G['bin']=pd.cut(G.d,B); out=[]
for bn,g in G.groupby('bin',observed=True):
    d=dict(bin=str(bn),incidents=g.inc.nunique(),nodes=g.n.nunique(),toL=round(g.toL.median(),1))
    for s in 'ABC':
        v=g.groupby('inc')[s].mean().values; bt=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(1000)]; d[s]=f'{v.mean():.3f} ({np.quantile(bt,.025):.2f}-{np.quantile(bt,.975):.2f})'; d[s+'>99%']=round(g.groupby('inc')[s].apply(lambda x:(x>.99).mean()).mean(),3)
    out.append(d)
out=pd.DataFrame(out); pd.set_option('display.width',220); print(out.to_string()); out.to_json(f'/tmp/work/b13_{TAG}.json')
