import re, collections, numpy as np, pandas as pd, sys
from datetime import datetime
node=re.compile(r'c\d+-\d+c\d+s\d+n\d+(?![a-z0-9])'); ts=lambda s: datetime.fromisoformat(s[:32]).timestamp()
rows=[]; halts=collections.defaultdict(list)
for l in open('/tmp/cray/events_month.txt',encoding='latin1'):
    k=l.split('|',2)[1]; t=ts(l.split(' ',1)[0]); tail=l.split('|svc:')[-1]
    if k in ('ec_node_failed','ec_node_unavailable') or (k=='ec_heartbeat_stop' and '[alert|' in l):
        for q in set(node.findall(tail)): rows.append((q,t,k,'power status reported as off' in l, l.split('|Text:')[-1].strip()[:80] if '|Text:' in l else ''))
    elif k=='ec_node_halt':
        for q in set(node.findall(tail)): halts[q].append(t)
e=pd.DataFrame(rows,columns='node t kind off text'.split()).sort_values(['node','t']); e['g']=((e.node!=e.node.shift())|(e.t-e.t.shift()>1800)).cumsum()
f=e.groupby('g').agg(node=('node','first'),T=('t','min'),off=('off','any'),kinds=('kind',lambda x:','.join(sorted(set(x)))),text=('text',lambda x:' / '.join(sorted(set(i for i in x if i))))).reset_index(drop=True).sort_values('T').reset_index(drop=True)
Tn=np.sort(f['T'].values); f['near']=np.searchsorted(Tn,f['T']+600,'right')-np.searchsorted(Tn,f['T']-600,'left')
f['halt']=[any(0<=t-x<=1800 for x in halts.get(n,[])) for n,t in zip(f.node,f['T'])]; f['day']=[datetime.fromtimestamp(t).strftime('%m-%d') for t in f['T']]
print('all episodes',len(f),'mass',(f.near>=50).sum(),'halted',(f.halt&(f.near<50)).sum(),'power off',(f.off&~f.halt&(f.near<50)).sum()); k=f[(f.near<50)&~f.halt&~f.off].copy(); print('kept',len(k)); k.to_parquet('/tmp/cray/kept.parquet'); f.to_parquet('/tmp/cray/episodes.parquet')
w=collections.defaultdict(list)
for n,t in zip(k.node,k['T']): w[n].append(t)
con=collections.defaultdict(list)
for l in open('/tmp/cray/console_near.txt',encoding='latin1'):
    if not l.startswith('console-'): continue
    p=l.split(' ',3)
    if len(p)<4 or p[2] not in w: continue
    try: t=ts(p[1])
    except Exception: continue
    con[p[2]].append((t,p[3].rstrip()))
S=[];kind=[];first=[]
for n,t in zip(k.node,k['T']):
    c=sorted(con.get(n,[])); b=[x for x in c if t-600<=x[0]<=t+5]; pn=[x[0] for x in b if 'Kernel panic - not syncing' in x[1]]
    if pn: S.append(pn[0]); kind.append('panic')
    else:
        q=[x[0] for x in c if x[0]<=t]; S.append(q[-1] if q else np.nan); kind.append('no panic' if q else 'no console')
k['S']=S; k['how']=kind; k['lag']=k['T']-k['S']; Z=k.sort_values('T'); Z['inc']=(Z['T'].diff()>1800).cumsum(); Z.to_parquet('/tmp/cray/h4.parquet')
