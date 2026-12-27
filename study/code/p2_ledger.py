"""Addendum P-B: the whole bill of a deployment. Every alert makes the job on its unit write one checkpoint (at most one per job and hour); every checkpoint that is finished before the loss counts, whenever and wherever the alert came.
Two baselines: jobs write no other checkpoints, or they write them at the best single interval of the system. Control: the same alert times on random busy units.
usage: p2_ledger.py mira|theta|stampede|m100 [draws]"""
import sys, json, glob, numpy as np, pandas as pd
from numba import njit
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
SYS=sys.argv[1]; R=int(sys.argv[2]) if len(sys.argv)>2 else 200; D='/tmp/work/'; O=D+'anyunit/'; W=jc.Window(); rng=np.random.default_rng(0); say=lambda *x: print(*x,flush=True); B=(.1,.25,.5,1,2,5); TAU=dict(m100=8,stampede=3,mira=8,theta=12)[SYS]*3600.
CK=dict(mira=jc.checkpoint_minutes(16,4,240,share=.3,nodes_per_link=128),theta=jc.checkpoint_minutes(208,1,172,share=.3),stampede=jc.checkpoint_minutes(32,1,150,share=.3),m100=jc.checkpoint_minutes(320,2,np.inf,share=.3))[SYS]
DEP=[]      # (standard, seed, budget, block, name of the candidate, table t/job in the later period)
if SYS in ('mira','theta'):
    P=f'{D}learn/{SYS}_'; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut=meta['t0'],meta['t1'],meta['cut']; c30=t0+.3*(t1-t0); J=pd.read_parquet(f'{O}{SYS}_jobs.parquet'); L=pd.read_parquet(f'{O}{SYS}_losses.parquet').sort_values('S').drop_duplicates('job'); A=pd.read_parquet(f'{O}{SYS}_alerts.parquet'); A=A[(A.t>=cut)&(A.t<t1)&(A.job>=0)]; AL={k:g[['t','job']] for k,g in A.groupby('rule')}
    C=pd.read_csv(f'{D}final/{SYS}_choice.csv'); names={'events':'events','jobs, limit per rule':'jobs','jobs, gate 1':'test 1'}
    for r in C.itertuples():
        if r.standard in names and r.pick!='none': DEP.append((names[r.standard],-1,r.budget,0,r.pick))
    z=np.load(P+'scores.npz'); m=np.load(P+'in.npz'); base=float(m['base']); D1=(cut-c30)/86400
    def threshold(x,b,d):
        h,s=x[:,0],x[:,2]; mx=pd.Series(s).groupby(h).max(); u=np.sort(mx.unique()); lo,hi=0,len(u); T=mx.index.values*3600.
        while lo<hi:
            c=(lo+hi)//2
            if jc.notifications(T[mx.values>=u[c]],W)<=b*d: hi=c
            else: lo=c+1
        return u[lo] if lo<len(u) else np.inf
    for seed in (0,1,2):
        for nm in ('job','hw','both'):
            f0,f1=z[f'top|{nm}|{seed}|fin|0'],z[f'top|{nm}|{seed}|fin|1']
            for b in B: q=f1[f1[:,2]>=threshold(f0,b,D1)]; k=f'model {nm}|{seed}|{b}'; AL[k]=jc.thin(pd.DataFrame(dict(t=base+q[:,0]*3600,unit=q[:,1].astype(int),job=q[:,3].astype(int))),W)[['t','job']]; DEP.append((f'every model, {nm}',seed,b,0,k))
elif SYS=='stampede':
    P=D+'fresco/'; d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','nh','st','last']); held=d.drop_duplicates(['jid','host']).groupby('jid').size(); d['last']=d.groupby('jid')['last'].transform('max'); J=d.drop_duplicates('jid').rename(columns={'jid':'jobid','nh':'nodes'}).reset_index(drop=True); del d; J['nodes']=J.nodes.fillna(1).clip(lower=1); J['units']=held.reindex(J.jobid).values
    sl=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).slot; t0,t1=float(sl.min()*600),float(sl.max()*600+600); cut=t0+.6*(t1-t0); id_=pd.Series(np.arange(len(J)),index=J.jobid.values); K=pd.read_parquet(P+'k_losses.parquet').sort_values('S').drop_duplicates('job').set_index('job').S; lost=J.index[(J.st.astype(str)=='NODE_FAIL')]; s=K.reindex(J.jobid[lost]).values; L=pd.DataFrame(dict(job=lost,S=np.where(np.isnan(s),J['last'].values[lost].astype(float),s)))
    al=pd.read_pickle(P+'m2_alerts.pkl')['later']; AL={k:pd.DataFrame(dict(t=g.t.values,job=id_.reindex(g.job.values).values.astype(int))) for k,g in al.items()}; C=pd.read_csv(P+'m2_choice.csv')
    for r in C.itertuples():
        if r.standard in ('per rule','test 1') and r.pick!='none': DEP.append(({'per rule':'jobs'}.get(r.standard,r.standard),r.seed,r.budget,0,f'{r.seed}|{r.budget:g}|{r.pick}'))
    for k in AL: s,b,nm=k.split('|'); DEP.append((f'every model, {nm}',int(s),float(b),0,k))
else:
    rows=pd.read_parquet(D+'x3_job_rows.parquet'); J=rows.drop_duplicates('job').set_index('job').sort_index()[['a','e','nodes']]; J['units']=rows.groupby('job').unit.nunique(); assert (J.index==np.arange(len(J))).all(); key=rows.drop_duplicates(['unit','a']).set_index(['unit','a']).job; bl=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); cut,t1=bl.start[153],bl.stop[158]
    L=pd.read_parquet(D+'x1_job_losses.parquet'); L['job']=key.reindex(pd.MultiIndex.from_frame(L[['unit','a']])).values; say('lost jobs with a job row',L.job.notna().mean()); L=L[L.job.notna()].sort_values('S'); L['job']=L.job.astype(int); L=L.drop_duplicates('job'); AL={}
    for s in (0,1,2):
        A=pd.read_parquet(f'{D}x1_alerts_seed{s}.parquet'); A=A[A.part=='t']; at=pd.read_parquet(f'{D}x3_jobs_seed{s}.parquet')
        for (f,b,m),g in A.groupby(['fold','budget','set']): AL[f'{s}|{f}|{b:g}|{m}']=at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job']]
        C=pd.read_csv(f'{D}final/m100_choice_seed{s}.csv'); C=C[(C.evidence=='history')&(C['pick']!='none')]
        for r in C.itertuples():
            if r.standard in ('events','jobs, limit per rule','jobs, gate 1'): DEP.append(({'jobs, limit per rule':'jobs','jobs, gate 1':'test 1'}.get(r.standard,r.standard),s,r.budget,r.fold,f'{s}|{r.fold}|{r.budget:g}|{r.pick}'))
        for f in range(153,159):
            for b in B:
                for m in 'ABC': DEP.append((f'every model, {m}',s,b,f,f'{s}|{f}|{b:g}|{m}'))
a,e,n,units=[J[c].values.astype(float) for c in ('a','e','nodes','units')]; S=np.full(len(J),np.nan); S[L.job.values]=L.S.values; S[S<=a]=np.nan; end=np.where(np.isnan(S),e,S); c=np.nan_to_num(np.asarray(CK(np.maximum(n,1)),float)); span=lambda lo,hi: (n*np.clip(np.minimum(end,hi)-np.maximum(a,lo),0,None)).sum()/3600
lost=np.flatnonzero(~np.isnan(S)&(np.nan_to_num(S)>=cut)&(np.nan_to_num(S)<t1)); used=span(cut,t1); inc=np.zeros(len(J),int); inc[lost]=jc.incidents(S[lost],30); base0=(n[lost]*(S[lost]-a[lost])).sum()/3600
last=lambda j: a[j]+np.floor(np.maximum(S[j]-c[j]*60-a[j],0)/TAU)*TAU
base1=(n[lost]*(S[lost]-last(lost))).sum()/3600; run=(end>cut)&(a<t1); k_=np.floor(np.maximum(np.minimum(end,t1)[run]-a[run]-1,0)/TAU)-np.floor(np.maximum(cut-a[run],0)/TAU); cost1=(k_*n[run]*c[run]).sum()/60; say(SYS,'later: lost jobs',len(lost),'incidents',len(np.unique(inc[lost])),'node-hours used',round(used),'| lost without checkpoints',round(base0),f'{100*base0/used:.3f}%','| best interval: checkpoints',round(cost1),'lost',round(base1),f'total {100*(cost1+base1)/used:.3f}%')
isl=np.zeros(len(J),bool); isl[lost]=True
@njit
def bill(j,t,gap,isl,a,S,c,n,last):
    """j, t sorted by job and time; returns the number of checkpoints, their node-hours, and the node-hours saved without and with periodic checkpoints"""
    k=0; cost=0.; s0=0.; s1=0.; i=0; m=len(j)
    while i<m:
        q=j[i]; until=-1e18; best=-1.
        while i<m and j[i]==q:
            if t[i]>=until:
                until=t[i]+gap; k+=1; cost+=n[q]*c[q]/60
                if isl[q] and t[i]>a[q] and t[i]+c[q]*60<=S[q]: best=t[i]
            i+=1
        if best>0: s0+=n[q]*(best-a[q])/3600; s1+=n[q]*max(best-last[q],0.)/3600
    return k,cost,s0,s1
LAST=np.zeros(len(J)); LAST[lost]=last(lost); o=np.argsort(a,kind='stable'); ao,eo,uo=a[o],end[o],units[o]; longest=float(np.quantile((end-a)[run],1)); say('longest job (h)',round(longest/3600,1))
@njit
def draw(ts,R,ao,eo,uo,longest,seed):
    """for every time R jobs that run then, drawn in proportion to the units they hold"""
    np.random.seed(seed); out=np.full((len(ts),R),-1,np.int64); buf=np.empty(200000,np.int64); cw=np.empty(200000)
    for i in range(len(ts)):
        t=ts[i]; k=np.searchsorted(ao,t,'right')-1; m=0; s=0.
        while k>=0 and ao[k]>=t-longest:
            if eo[k]>t: buf[m]=k; s+=uo[k]; cw[m]=s; m+=1
            k-=1
        if m:
            for r in range(R): out[i,r]=buf[min(np.searchsorted(cw[:m],np.random.random()*s,'right'),m-1)]
    return out
def go(j,t): q=np.lexsort((t,j)); return bill(j[q],t[q],3600.,isl,a,S,c,n,LAST)
res={}
for nm in dict.fromkeys(x[4] for x in DEP):
    g=AL.get(nm); g=pd.DataFrame(dict(t=[],job=[])) if g is None else g; j,t=g.job.values.astype('i8'),g.t.values.astype(float); real=go(j,t) if len(j) else (0,0.,0.,0.)
    if len(j): z_=draw(t,R,ao,eo,uo,longest,1); rd=np.array([go(o[z_[:,r]][z_[:,r]>=0],t[z_[:,r]>=0]) for r in range(R)])
    else: rd=np.zeros((R,4))
    res[nm]=(real,rd)
T=[]; DF=pd.DataFrame(DEP,columns=['standard','seed','budget','block','name'])
for (st,s,b),g in DF.groupby(['standard','seed','budget'],sort=False):
    real=np.sum([res[k][0] for k in g.name],axis=0); rd=np.sum([res[k][1] for k in g.name],axis=0); r=dict(system=SYS,standard=st,seed=s,budget=b,deployments=len(g),checkpoints=int(real[0]),spent=real[1],saved0=real[2],saved1=real[3]); net0,net1=rd[:,2]-rd[:,1],rd[:,3]-rd[:,1]
    r.update(change0=100*(real[1]-real[2])/base0,change1=100*(real[1]-real[3])/(cost1+base1),rnd_spent=rd[:,1].mean(),rnd_saved0=rd[:,2].mean(),rnd_saved1=rd[:,3].mean(),rnd_change0=-100*net0.mean()/base0,rnd0_lo=-100*np.quantile(net0,.975)/base0,rnd0_hi=-100*np.quantile(net0,.025)/base0,rnd_change1=-100*net1.mean()/(cost1+base1),better0=(net0<real[2]-real[1]).mean(),better1=(net1<real[3]-real[1]).mean()); T.append(r)
T=pd.DataFrame(T); T.to_csv(f'{O}p2_{SYS}.csv',index=False); pd.Series(dict(used=used,base0=base0,cost1=cost1,base1=base1,incidents=len(np.unique(inc[lost])),jobs=len(lost))).to_json(f'{O}p2_{SYS}.json'); say(T.round(2).to_string(index=False))
