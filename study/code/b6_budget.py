"""Addendum B, step B3. Equal notification budgets, three models, thresholds and choice from the validation block only, "none" allowed.
Alert: score above the threshold, node silent 60 min afterwards. Cost 'merged': alerts of the whole machine within 60 min of the first are one notification (at most 24 per day). Cost 'alert': every node alert is one notification.
Node standard: label events with an alert 30 to 90 min before the first bad snapshot. Job standard: interrupted jobs with an alert on the node that failed, X to H min before its last sign of life, while the job ran.
usage: b6_budget.py SCORES.npz TAG"""
import sys, json; sys.path.insert(0,'/tmp/work/code'); from common import *; from numba import njit
q_=np.load(sys.argv[1]); key,Q=q_['key'],q_['P']; TAG=sys.argv[2]; R_,T_=key//T,key%T; B_=block[T_]; close=lambda t:(t+t0+1)*900
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); FN=pd.read_parquet('/tmp/work/s1_failing_nodes.parquet'); JT=[]
for x in FN.itertuples():
    r=row[x.node] if x.node<1000 else -1; j=b.loc[x.i]
    if r>=0: JT.append((r,j.S if j.S==j.S else j.e,j.a,x.i,j.inc,j.n))
JT=np.array(JT); inc={int(u):int(c) for _,_,_,u,c,_ in JT}; siz={int(u):n for *_,u,_,n in JT}; beg={int(u):a for _,_,a,u,_,_ in JT}
STD=[(15,90),(5,90),(30,90),(15,1440)]
def jobslots(x,H):
    d={}
    for r,ref,a,u,c,n in JT:
        r=int(r); t=np.arange(int((ref-H*60)//900-t0-1),int((ref-x*60)//900-t0+1)); t=t[(t>=0)&(t<T)]; m=(ref-close(t)>=x*60)&(ref-close(t)<=H*60)&(close(t)>a); k=r*T+t[m]; j=np.minimum(np.searchsorted(key,k),len(key)-1)
        for s in k[key[j]==k]: d.setdefault(int(s),[]).append(int(u))
    return d
JS={s:jobslots(*s) for s in STD}
@njit
def thin(n,t,S=4):
    k=np.zeros(len(n),np.bool_); ln,q=-1,-1
    for i in range(len(n)):
        if n[i]!=ln: ln=n[i]; q=-1
        if t[i]>=q: k[i]=True; q=t[i]+S
    return k
@njit
def rates(n,t,rk,cuts,tmin,tmax,S=4,W=4):
    """for every cut c (slots with rank < c): number of node alerts and of merged notifications"""
    A=np.zeros(len(cuts),np.int64); M=np.zeros(len(cuts),np.int64); on=np.zeros(tmax-tmin+1,np.bool_)
    for ci in range(len(cuts)):
        c=cuts[ci]; on[:]=False; ln,q=-1,-1; a=0
        for i in range(len(n)):
            if rk[i]>=c: continue
            if n[i]!=ln: ln=n[i]; q=-1
            if t[i]>=q: q=t[i]+S; a+=1; on[t[i]-tmin]=True
        q=-1; m=0
        for i in range(len(on)):
            if on[i] and i>=q: m+=1; q=i+W
        A[ci]=a; M[ci]=m
    return A,M
@njit
def notif(ts,W=4):
    c=0;q=-1
    for t in ts:
        if t>=q: c+=1; q=t+W
    return c
ev=[np.flatnonzero(EV[r]) for r in range(N)]
def lim(m,M,n):
    """95% limit of the number of targets hit when n alerts fall on random slots; m = slots per target, M = all slots"""
    if not len(m) or n==0: return 0.,0
    p=1-np.exp(n*np.log1p(-np.asarray(m,float)/M)); d=np.array([1.])
    for x in p: d=np.convolve(d,[1-x,x])
    return p.sum(),int(np.searchsorted(np.cumsum(d),.95))
def evmap(f):
    """events of block f that have a scorable slot in the lead window -> slots per event"""
    out={}
    for r in range(N):
        for k in ev[r]:
            if k-1-LO>=0 and block[min(k-1-LO,T-1)]==f:
                s=np.arange(max(k-1-HI,0),k-LO); m=int(scor[r,s].sum())
                if m: out[(r,int(k))]=m
    return out
EVB={f:evmap(f) for f in range(152,159)}
def score(k):
    n,t=k//T,k%T; got=set()
    for a,x in zip(n,t):
        e=ev[a]; j=np.searchsorted(e,x+1+LO)
        if j<len(e) and e[j]<=x+1+HI: got.add((int(a),int(e[j])))
    o=dict(node=len(got),slots=len({y for _,y in got}))
    for s,d in JS.items():
        u={}
        for i in k:
            for v in d.get(int(i),()): u.setdefault(v,int(i)%T)
        o[f'job{s[0]}_{s[1]}']=len(u); o[f'inc{s[0]}_{s[1]}']=len({inc[v] for v in u})
        if s==(15,90): o['saved']=sum(siz[v]*(close(x)-beg[v])/3600 for v,x in u.items()); o['jobs']=','.join(map(str,sorted(u)))
    return o
BM=(.1,.25,.5,1,2,5,10,20); BA=(.1,.25,.5,1,2,5,10,20,50); OUT=[]
for f in FOLDS:
    I={'v':np.flatnonzero(B_==f-1),'t':np.flatnonzero(B_==f)}; end=np.flatnonzero(block==f-1)[-1]; I['v']=I['v'][T_[I['v']]<=end-9]; days={p:len(np.unique(T_[i]))/96 for p,i in I.items()}; nsl={p:len(i) for p,i in I.items()}; sl={}
    for p,i in I.items():
        ks=set(key[i].tolist()); g={}
        for s,us in JS[(15,90)].items():
            if s in ks:
                for u in us: g[u]=g.get(u,0)+1
        sl[p]=(list(EVB[f-1 if p=='v' else f].values()),list(g.values()))
    for i,s in enumerate('ABC'):
        iv=I['v']; sv=Q[iv,3+i]; top=min(400000,len(sv)-1); th0=np.partition(sv,len(sv)-top)[len(sv)-top]; m=sv>=th0; iv=iv[m]; sv=sv[m]; o=np.argsort(-sv,kind='stable'); rk=np.empty(len(o),int); rk[o]=np.arange(len(o)); ss=sv[o]
        cuts=np.unique(np.round(np.geomspace(1,len(ss)-1,350)).astype(int)); cuts=np.array([c for c in cuts if ss[c-1]>ss[c]]); A,M=rates(R_[iv],T_[iv],rk,cuts,int(T_[iv].min()),int(T_[iv].max())); it=I['t']; st=Q[it,i]
        for cost,BU,cnt in (('merged',BM,M),('alert',BA,A)):
            for B in BU:
                ok=np.flatnonzero(cnt/days['v']<=B); c=cuts[ok.max()] if len(ok) else 0; th=ss[c] if c else np.inf; rec=dict(fold=f,set=s,cost=cost,budget=B,th=th,sat=bool(len(ok)==len(cuts)))
                for p,ix,sc in (('v',iv,sv),('t',it,st)):
                    k=key[ix[sc>th]]; k=k[thin(k//T,k%T)] if len(k) else k; w=score(k); rec.update({f'{p}_{a}':x for a,x in w.items()}); rec[f'{p}_alerts']=len(k)/days[p]; rec[f'{p}_notif']=notif(np.sort(k%T))/days[p] if len(k) else 0.
                    e1,l1=lim(sl[p][0],nsl[p],len(k)); e2,l2=lim(sl[p][1],nsl[p],len(k)); rec.update({f'{p}_nodeE':e1,f'{p}_nodeL':l1,f'{p}_jobE':e2,f'{p}_jobL':l2,f'{p}_nev':len(sl[p][0]),f'{p}_njob':len(sl[p][1])})
                OUT.append(rec)
O=pd.DataFrame(OUT); O.to_parquet(f'/tmp/work/b6_{TAG}.parquet'); pd.set_option('display.width',250); pd.set_option('display.max_columns',60)
print(O.groupby(['cost','budget','set'])[['v_node','v_nodeL','v_job15_90','t_alerts','t_notif','t_node','t_nodeE','t_slots','t_job15_90','t_jobE','t_job5_90','t_job30_90','t_job15_1440','t_inc15_1440','t_saved']].agg({**{c:'sum' for c in ('v_node','v_nodeL','v_job15_90','t_node','t_nodeE','t_slots','t_job15_90','t_jobE','t_job5_90','t_job30_90','t_job15_1440','t_inc15_1440','t_saved')},'t_alerts':'mean','t_notif':'mean'}).round(2).to_string())
