"""For every label event (first bad 15-min snapshot after 24 clean slots, all 858 nodes): was the node silent (no heartbeat for more than 5 min) at that snapshot, and when was its last sign of life?
Output: /tmp/work/b7_event_loss.parquet with n, k, L, S, back, gap start shared by how many nodes, new boot time."""
import numpy as np, pandas as pd, glob, re, json
J=json.load(open('/tmp/replay/work/occ.json')); t0,T=J['t0'],J['T']; E=np.concatenate([x for x in (np.load(f)['E'] for f in sorted(glob.glob('/tmp/replay/work/rep/s1/*.npz'))) if x.ndim==2]); E=pd.DataFrame(E[:,:3],columns=['n','k','shared']).drop_duplicates(['n','k']); E['L']=(E.k+t0)*900.
M=[re.search(r'gaps_(\d\d-\d\d)',f)[1] for f in sorted(glob.glob('/tmp/work/gaps_*.parquet'))]; G=[];H=[]
for m in M: G.append(pd.read_parquet(f'/tmp/work/gaps_{m}.parquet')); H.append(pd.read_parquet(f'/tmp/work/gapsedge_{m}.parquet'))
G=pd.concat(G); H=pd.concat(H).sort_values(['node','first']); nx=H.groupby('node').shift(-1); b=pd.DataFrame(dict(node=H.node,last=H.end,next=nx['first'],b0=H.vl,b1=nx.vf)); b=b[b.next.notna()&(b.next-b['last']>300)&(b.next-b['last']<3*86400)]; G=pd.concat([G,b]).sort_values(['node','last']).reset_index(drop=True)
s=np.sort(G['last'].values); G['near']=np.searchsorted(s,G['last'].values+150,'right')-np.searchsorted(s,G['last'].values-150,'left'); G['newboot']=(G.b1-G.b0).abs()>60
cov={n:(x['first'].values,x['end'].values) for n,x in H.groupby('node')}; D={n:x for n,x in G.groupby('node')}; out=[]
for n,k,sh,L in E[['n','k','shared','L']].itertuples(index=False):
    c=cov.get(n)
    if c is None or not ((c[0]<=L)&(c[1]>=L-7200)).any(): out.append((np.nan,np.nan,-1,False,False)); continue
    g=D.get(n); r=(np.nan,np.nan,0,False,True)
    if g is not None:
        a,e=g['last'].values,g['next'].values; i=np.searchsorted(a,L,'right')-1
        if i>=0 and e[i]>=L-120: r=(a[i],e[i],int(g.near.values[i]),bool(g.newboot.values[i]),True)
    out.append(r)
E[['S','back','near','newboot','hb']]=pd.DataFrame(out,index=E.index); E['lag']=(E.L-E.S)/60; E.to_parquet('/tmp/work/b7_event_loss.parquet'); print('events',len(E),'with heartbeat data',int(E.hb.sum()),'silent at the snapshot',int(E.S.notna().sum()),'lag <= 45 min',int((E.lag<=45).sum()),'and new boot',int(((E.lag<=45)&E.newboot).sum())); q=E[E.lag<=45]; print('lag, min',q.lag.quantile([.1,.25,.5,.75,.9]).round(1).to_dict(),'| shared by <=49 nodes',int((q.near<=49).sum())); print(pd.crosstab(pd.cut(E.lag,[0,5,10,15,20,25,30,45,60,120,1e6]).astype(str),E.newboot)); print('silence shared with many nodes:',pd.cut(q.near,[0,5,49,200,600,2000]).value_counts(sort=False).to_dict())
