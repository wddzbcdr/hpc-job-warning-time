"""Addendum V, step 6 (Stampede): the when-only score on every running host, alerts at six budgets (threshold from the selection period), and whether it says which job is at risk.
Writes a table of alerts in the format of data/tables, to be judged by toolkit/examples/stampede.py. usage: z6_when_deploy.py [age]   (age: the variant trained only against jobs of the same age, added later)"""
import sys, glob, os, time, json; AGE='age' in sys.argv[1:]; sys.path.insert(0,'/mnt/project-files/paper2/code'); sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); from z_when import *; import jobclock as jc, fasttree
P='/tmp/work/fresco/'; O='/tmp/work/when/'; T0=time.time(); say=lambda *x: print(*x,round(time.time()-T0),flush=True); USE=['cpu','mem','memc','nfs','blk','cpudev','memdev']; FLOOR=np.array([1,.1,.1,.5,.01,1,.1]); LAG=np.array([1,2,4]); FAR=np.array([2100.,3900.,7500.]); DAY=86400.; W_=jc.Window(); B=(.5,1,2,5,10,20)
A=pd.read_parquet(O+'pairs.parquet'); W=pd.read_parquet(O+'rows.parquet'); m=A.set_index('pid'); W['kind']=m.kind.reindex(W.pid).values; W['part']=m.part.reindex(W.pid).values.astype(int); U=W[W.kind.str.startswith('loss')].reset_index(drop=True); z=np.load(O+'series.npz'); st,en,t,X=[z[k] for k in ('st','en','t','X')]; F=changes(X,t,st,en,FLOOR,LAG,FAR); M={}
for s in (0,1,2):
    for tag,end in (('a',6),('b',9),('f',12)): V=weights(U[U.part<end],A,s); V=V[V.cell!=1] if AGE else V; M[s,tag]=fasttree.flatten(tree(F,V,s))
del F,X,t,z; say('fitted')
meta=json.load(open('/mnt/project-files/paper2/data/tables/stampede_meta.json')); c30,cut,t1=meta['start'],meta['cut'],meta['t1']; t0=(c30-.3*t1)/.7; c45=t0+.45*(t1-t0); d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','nh']); hosts=np.sort(d.host.unique()); J=d.drop_duplicates('jid').sort_values('jid'); jid,ja,jn=J.jid.values,J.a.values.astype(float),J.nh.fillna(1).clip(lower=1).values; del d,J
prev=None; TT,HH,JJ,SS=[],[],[],[]; cols=np.arange(42)
for f in sorted(glob.glob(P+'feat/*.parquet')):
    r=pd.read_parquet(f,columns=['t','host','jid']+USE)
    if r.t.max()<c30-40*DAY: continue
    cur=r; r=pd.concat([prev[prev.jid.isin(r.jid.unique())],r]) if prev is not None else r; new=np.r_[np.zeros(len(r)-len(cur),bool),np.ones(len(cur),bool)]; o=np.lexsort((r.t.values,r.jid.values,r.host.values)); r=r.iloc[o]; new=new[o]; k=r.host.values.astype('i8')*10**9+r.jid.values; s_=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]); e_=np.r_[s_[1:],len(k)]; t=r.t.values.astype('i8'); G=changes(r[USE].values.astype('f4'),t,s_,e_,FLOOR,LAG,FAR); q=new&(t>=c30); G,tt=G[q],t[q].astype(float); v=np.empty((len(tt),3),'f4')
    for s in (0,1,2):
        for tag,k in (('a',tt<c45),('b',(tt>=c45)&(tt<cut)),('f',tt>=cut)):
            if k.any(): v[k,s]=fasttree.score(M[s,tag],G[k] if not k.all() else G,cols)
    TT.append(tt); HH.append(np.searchsorted(hosts,r.host.values[q]).astype('i4')); JJ.append(r.jid.values[q]); SS.append(v); prev=cur[cur.t>cur.t.max()-3*DAY]; say(os.path.basename(f),len(tt))
t,hi,job,S=np.concatenate(TT),np.concatenate(HH),np.concatenate(JJ),np.concatenate(SS); del TT,HH,JJ,SS; slot=(t//1800).astype('i8'); s1=(t>=c30)&(t<cut); s2=t>=cut; D1=(cut-c30)/DAY; say('rows',len(t))
def alerts(v,m,thr): i=np.flatnonzero(m&(v>=thr)); return jc.thin(pd.DataFrame(dict(t=t[i],unit=hi[i],job=job[i])),W_)
def threshold(v,b):
    """lowest score that keeps the number of notifications in the selection period within the budget (as in m2_select.py)"""
    k=slot[s1]; x=v[s1]; o=np.argsort(k,kind='stable'); k,x=k[o],x[o]; q=np.flatnonzero(np.r_[True,k[1:]!=k[:-1]]); mx=np.maximum.reduceat(x,q); ts=k[q]*1800.; u=np.unique(mx); lo,h=0,len(u)
    while lo<h:
        c=(lo+h)//2
        if jc.notifications(ts[mx>=u[c]],W_)<=b*D1: h=c
        else: lo=c+1
    while lo<len(u):
        a=alerts(v,s1,u[lo])
        if jc.notifications(a.t.values,W_)<=b*D1: return u[lo],a
        lo+=max(1,(len(u)-lo)//2000)
    return np.inf,alerts(v,s1,np.inf)
R=[]
for s in (0,1,2):
    for b in B:
        thr,a=threshold(S[:,s],b); l=alerts(S[:,s],s2,thr)
        for nm,x in (('cand',a),('later',l)): R.append(x.assign(part=nm,seed=s,budget=float(b),model='when',nodes=jn[np.searchsorted(jid,x.job.values)]))
        say('seed',s,'budget',b,'threshold',round(float(thr),3),'alerts',len(a),len(l),'per day',round(jc.notifications(a.t.values,W_)/D1,2),round(jc.notifications(l.t.values,W_)/((t1-cut)/DAY),2))
R=pd.concat(R,ignore_index=True); T='/tmp/work/when/tables_age/' if AGE else '/tmp/work/when/tables/'; os.makedirs(T,exist_ok=True); R.to_parquet(T+'stampede_alerts.parquet')
for f in ('meta.json','jobs.parquet','losses.parquet','lost_jobs.parquet'):
    if not os.path.exists(f'{T}stampede_{f}'): os.symlink(f'/mnt/project-files/paper2/data/tables/stampede_{f}',f'{T}stampede_{f}')
# who: the rows 15 to 90 min before a loss against up to 300 other running hosts in the same half hour
rng=np.random.default_rng(0); L=pd.read_parquet(P+'k_losses.parquet'); L=L[L.S>=c30]; code=hi.astype('i8')*10**9+job; o=np.argsort(code,kind='stable'); cs=code[o]; so=np.argsort(slot,kind='stable'); ss=slot[so]; Q=[]
for r in L.itertuples():
    c=int(r.unit)*10**9+int(r.job); i=o[np.searchsorted(cs,c,'left'):np.searchsorted(cs,c,'right')]; x=(r.S-t[i])/60; i=i[(x>=15)&(x<=90)&(t[i]>=r.a)]
    if not len(i): continue
    w=[]
    for j in i:
        a,b=np.searchsorted(ss,slot[j],'left'),np.searchsorted(ss,slot[j],'right'); g=so[rng.integers(a,b,300)]; g=g[hi[g]!=hi[j]]; w.append((S[g]<S[j]).mean(0)+.5*(S[g]==S[j]).mean(0))
    Q.append((r.inc,r.S>=cut,*np.mean(w,0)))
Q=pd.DataFrame(Q,columns=['inc','late',0,1,2]); Q['who']=Q[[0,1,2]].mean(axis=1)
for late in (False,True): g=Q[(Q.late==late)&Q.who.notna()].groupby('inc').who.mean(); say('who','later' if late else 'selection',[round(float(x),3) for x in ci(g,rng)],len(g))
Q.to_csv(O+('who_age.csv' if AGE else 'who.csv'),index=False)
