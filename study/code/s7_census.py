"""Node-loss events on Marconi100 (addendum B, deviation 1): heartbeat silent for more than 5 min, a new boot time afterwards, and a job on the node at the last sign of life. Plain gaps are far too common in this metric (2.4 million) to count as losses.
Month files are joined at their borders. Output: every isolated silence with the job state around it."""
import numpy as np, pandas as pd, glob, re, sys
M=[re.search(r'gaps_(\d\d-\d\d)',f)[1] for f in sorted(glob.glob('/tmp/work/gaps_*.parquet'))]; G=[]; E=[]
for m in M: G.append(pd.read_parquet(f'/tmp/work/gaps_{m}.parquet').assign(m=m)); E.append(pd.read_parquet(f'/tmp/work/gapsedge_{m}.parquet').assign(m=m))
G=pd.concat(G); E=pd.concat(E).sort_values(['node','first']); nx=E.groupby('node').shift(-1); b=pd.DataFrame(dict(node=E.node,last=E.end,next=nx['first'],b0=E.vl,b1=nx.vf,m=E.m)); b=b[b.next.notna()&(b.next-b['last']>300)&(b.next-b['last']<3*86400)]   # borders of consecutive files; longer holes are missing months
G=pd.concat([G,b]).sort_values(['node','last']).reset_index(drop=True); print('gaps',len(G))
s=np.sort(G['last'].values); w=np.searchsorted(s,G['last'].values+150,'right')-np.searchsorted(s,G['last'].values-150,'left'); G['near']=w; G['len']=G.next-G['last']; G['reboot']=(G.b1-G.b0).abs()>60
print('nodes starting a silence within +-2.5 min, share of gaps', pd.Series(pd.cut(w,[0,2,5,10,20,49,100,300,2000])).value_counts(normalize=True).sort_index().round(4).to_dict())
G['isolated']=G.near<=49; G=G[G.reboot]; print('silences that end with a new boot time',len(G),'of these isolated',int(G.isolated.sum()))
J=np.load('/tmp/work/jobs.npz') if False else None
L=pd.concat([pd.read_parquet(f,columns=['node','a','e','state','job','month']) for f in sorted(glob.glob('/tmp/work/jobs_*.parquet'))]).drop_duplicates(['node','a','e','job']); print('job rows',len(L))
# job on the node at the last sign of life
L=L.sort_values(['node','a']); out=np.full(len(G),-1); g=G.reset_index(drop=True); res=[]
for n,x in g.groupby('node'):
    j=L[L.node==n]; a,e=j.a.values,j.e.values; o=np.argsort(a); a,e,st=a[o],e[o],j.state.values[o]; cm=np.maximum.accumulate(e) if len(e) else e
    for i,t in zip(x.index,x['last'].values):
        k=np.searchsorted(a,t,'right'); lo=max(0,k-400); r=np.flatnonzero(e[lo:k]>t)+lo; res.append((i,len(r),int((st[r]=='NODE_FAIL').sum()),','.join(sorted(set(map(str,st[r])))) if len(r) else '',float(e[r].min()-t) if len(r) else np.nan,float(e[r].max()-t) if len(r) else np.nan))
r=pd.DataFrame(res,columns='i jobs nf states emin emax'.split()).set_index('i'); g=g.join(r); g.to_parquet('/tmp/work/s7_losses.parquet')
q=g[g.jobs>0]; print('losses (new boot time) with a job on the node',len(q),'| of these rebooted',int(q.reboot.sum()),'| any NODE_FAIL job',int((q.nf>0).sum()))
print('by length (min):',pd.cut(q.len/60,[5,6,8,10,15,30,60,240,1440,1e6]).value_counts().sort_index().to_dict())
print('rebooted or longer than 15 min:',q[(q.reboot)|(q.len>900)].shape[0]); z=q[(q.reboot)|(q.len>900)]; print(z.states.value_counts().head(12).to_dict()); print('end of the last job minus last sign of life, min',(z.emax/60).quantile([.05,.25,.5,.75,.95]).round(1).to_dict())
