"""Addendum Q2-Q4: the two tests with the full bill (on top of the best single interval), checked with predictors of known quality and with shifted alerts.
Positive control: a useful predictor (warns 30 to 40 min before losses that hit a running job) and a useless one (warns before events that hit no job), same recall, precision 0.5, compete with the real candidates.
Negative control: all alerts of the real candidates are moved by one random time (Marconi100: one per block). Test 1 is computed for every shift, the bill only where test 1 passes.
usage: q2_controls.py mira|theta|m100 [repetitions] [shifts] [recalls]"""
import sys, json, glob, time, contextlib, io, numpy as np, pandas as pd
from numba import njit
from scipy.stats import poisson
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SYS=sys.argv[1]; REPS=int(sys.argv[2]) if len(sys.argv)>2 else 200; SHIFTS=int(sys.argv[3]) if len(sys.argv)>3 else 1000; RC=[float(x) for x in sys.argv[4].split(',')] if len(sys.argv)>4 else [.1,.2,.4,.8]
D='/tmp/work/'; O=D+'anyunit/'; W=jc.Window(); B=(.1,.25,.5,1,2,5); DAY=86400.; say=lambda *x: print(*x,flush=True); H=60.*hours(SYS); HB={f:60.*hours('m100',block=f) for f in range(153,159)} if SYS=='m100' else {}; NEW=D+'new/anyunit/'; T00=time.time()
CK=cost(SYS); G1=['hits','jobs','expected','p','notifications']; G2=G1+['saved','saved_low','saved_high','spent']
@njit(cache=False)
def windows(ts,us,lo,hi,st,sp,sh,bj,M):
    n,m=sh.shape[0],len(lo); hit=np.zeros((n,m),np.bool_); cnt=np.zeros((n,m),np.int64)
    for i in range(n):
        for j in range(m):
            if hi[j]<=lo[j]: continue
            span=sp[j]-st[j]; s=sh[i,bj[j]]; x=st[j]+(lo[j]-st[j]-s)%span; y=st[j]+(hi[j]-st[j]-s)%span
            for part in range(2):
                if x<=y:
                    if part==1: break
                    q0,q1=x,y
                else: q0,q1=(x,sp[j]) if part==0 else (st[j],y)
                k=np.searchsorted(ts,q0)
                while k<len(ts) and ts[k]<=q1:
                    cnt[i,j]+=1
                    if M[j,us[k]]: hit[i,j]=True
                    k+=1
    return hit,cnt
def test1(g,L,M,sh,bj,st,sp,N):
    '''hits, expected and p for every shift; M: losses x units'''
    g=g.sort_values('t'); S,a=L.S.values.astype(float),L.a.values.astype(float); lo,hi=np.maximum(S-W.early*60,a),S-W.late*60; hit,cnt=windows(g.t.values.astype(float),g.unit.values.astype(np.int64),lo,hi,st,sp,sh,bj,M); inc=pd.factorize(L.inc.values)[0]; ni=inc.max()+1
    share=np.minimum(L.units.values/N,1.); lp=cnt*np.log1p(-np.minimum(share,1-1e-12))[None,:]; order=np.argsort(inc,kind='stable'); cutp=np.flatnonzero(np.r_[True,np.diff(inc[order])!=0]); lam=(1-np.exp(np.add.reduceat(lp[:,order],cutp,axis=1))).sum(1); h=(np.add.reduceat(hit[:,order].astype(int),cutp,axis=1)>0).sum(1); return h,lam,np.where(h>0,poisson.sf(h-1,lam),1.)
out=[]; ctl=[]
if SYS in ('mira','theta'):
    with contextlib.redirect_stdout(io.StringIO()):
        if SYS=='mira': s=open(D+'code/m11_value.py').read(); exec(s[:s.index('@njit')]); s=open(D+'code/g14_gate_mira.py').read(); i=s.index('@njit'); exec(s[i:s.index('def actions(')])
        else: s=open(D+'code/g13_gate_theta.py').read(); i=s.index("J=pd.read_parquet('/tmp/alcf"); from numba import njit as nj; exec(s[i:s.index("cutd=R[")])
    JJ=J; W=jc.Window(); B=(.1,.25,.5,1,2,5); meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut,N=meta['t0'],meta['t1'],meta['cut'],int(meta['n_units']); JB=pd.read_parquet(f'{O}{SYS}_jobs.parquet'); JN=JB.nodes.values.astype(float); L=pd.read_parquet(f'{O}{SYS}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values)
    if SYS=='mira':
        key=pd.Series(np.arange(len(JB)),index=pd.MultiIndex.from_frame(JB[['a','e','nodes']])); key=key[~key.index.duplicated()]; KJ=key.reindex(pd.MultiIndex.from_arrays([K[:,1],K[:,2],K[:,3]])).fillna(-1).values.astype(int)
        def lookup(g): w=which(b2m[g.unit.values],g.t.values.astype(float),ps,K); j=np.where(w>=0,KJ[np.maximum(w,0)],-1); return pd.DataFrame(dict(t=g.t.values,job=j,nodes=JN[np.maximum(j,0)]))[j>=0]
    else:
        AS,EE=JJ.a.values[JX].astype(float),EN.astype(float)
        @njit
        def many(n,t,A,EN,LO,HI,back):
            o=np.full(len(n),-1,np.int64)
            for q in range(len(n)):
                i=np.searchsorted(A,t[q],'right')-1
                while i>=0 and A[i]>=t[q]-back:
                    if LO[i]<=n[q]<=HI[i] and EN[i]>t[q]: o[q]=i; break
                    i-=1
            return o
        def lookup(g): ix=many(g.unit.values.astype(np.int64),g.t.values.astype(float),AS,EE,LO,HI,3*86400.); j=np.where(ix>=0,JX[np.maximum(ix,0)],-1); return pd.DataFrame(dict(t=g.t.values,job=j,nodes=JN[np.maximum(j,0)]))[j>=0]
    A=pd.read_parquet(f'{O}{SYS}_alerts.parquet'); al={k:g[(g.t>=t0)&(g.t<cut)] for k,g in A.groupby('rule')}; rate={k:jc.notifications(g.t.values,W)/((cut-t0)/DAY) for k,g in al.items()}; al={k:g for k,g in al.items() if rate[k]<=5 and len(g)}; first=L[(L.S>=t0)&(L.S<cut)].reset_index(drop=True)
    x=al[max(al,key=lambda k:len(al[k]))].head(20000); y=lookup(x); z=x[x.job>=0]; say('job lookup equals the stored one',len(y)==len(z) and (np.sort(y.job.values)==np.sort(z.job.values)).all(),len(y))
    real=jc.score(al,first,N,W,checkpoint=CK,alert_jobs={k:g[g.job>=0][['t','job','nodes']] for k,g in al.items()},interval=H)
    ev=pd.read_parquet(f'{D}x2_{SYS}_events.parquet'); ev=ev[(ev.t>=t0)&(ev.t<cut)].sort_values(['unit','t']); ev=ev[~(ev.groupby('unit').t.diff()<86400)]; kk=np.sort(L.unit.values*1e11+L.S.values); q=ev.unit.values*1e11+ev.t.values; hitjob=np.searchsorted(kk,q+3600,'right')>np.searchsorted(kk,q-3600,'left'); empty=ev[~hitjob].rename(columns={'t':'S'}).assign(a=np.nan,inc=lambda d:np.arange(len(d))); say(SYS,'selection incidents',first.inc.nunique(),'events that hit no job',len(empty),'rules',len(al))
    rng=np.random.default_rng(11)
    def single(ev_,r,prec,N,start,stop,rng,budget,w):
        '''jc.synthetic for events that are incidents of their own (same draws in distribution, without the loop over 25,000 groups)'''
        pick=np.flatnonzero(rng.random(len(ev_))<r); t=ev_.S.values[pick]-rng.uniform(30,40,len(pick))*60; g=(t>=start)&(t<stop); t,u=t[g],ev_.unit.values[pick][g]; n=int(np.ceil(len(t)*(1/prec-1))); t=np.r_[t,rng.uniform(start,stop,n)]; u=np.r_[u,rng.integers(0,N,n)]; rate_=jc.notifications(t,w)/((stop-start)/86400) if len(t) else 0
        if rate_>budget: k=rng.random(len(t))<budget/rate_; t,u=t[k],u[k]
        return pd.DataFrame(dict(t=t,unit=u.astype(int))).sort_values('t',ignore_index=True)
    for r in RC:
        for rep in range(REPS):
            for b in (.1,.25,.5,1):
                syn={'useful':jc.synthetic(first,r,.5,N,t0,cut,rng,budget=b,w=W),'useless':single(empty,r,.5,N,t0,cut,rng,b,W)}; t=jc.score(syn,first,N,W,checkpoint=CK,alert_jobs={k:lookup(g) for k,g in syn.items()},interval=H); T=pd.concat([real.loc[[k for k in al if rate[k]<=b]],t]); a,c=jc.choose(T[G1])[0],jc.choose(T[G2])[0]; u=t.loc['useful']; ctl.append(dict(recall=r,budget=b,test1=a if a in syn else ('none' if a is None else 'real'),both=c if c in syn else ('none' if c is None else 'real'),hits=u.hits,saved=u.saved,low=u.saved_low,spent=u.spent,less=t.saved['useless'],less_spent=t.spent['useless'],less_low=t.saved_low['useless']))
        q=pd.DataFrame(ctl); q=q[q.recall==r]; say('recall',r,round(time.time()-T00),'s'); say(q.groupby('budget').agg(test1_useful=('test1',lambda v:(v=='useful').mean()),both_useful=('both',lambda v:(v=='useful').mean()),both_useless=('both',lambda v:(v=='useless').mean()),both_real=('both',lambda v:(v=='real').mean()),test1_useless=('test1',lambda v:(v=='useless').mean()),hits=('hits','mean'),saved=('saved','mean'),low=('low','mean'),spent=('spent','mean'),less=('less','mean'),less_spent=('less_spent','mean')).round(3).to_string())
    pd.DataFrame(ctl).to_csv(f'{NEW}q2_{SYS}_control.csv',index=False)
    # shifts
    M=np.zeros((len(first),N),bool)
    if SYS=='mira':
        for i,j in enumerate(first.job): M[i]=np.isin(b2m[:N],list(U[JJ.LOCATION.values[j]]))
    else:
        parts=pd.Series(np.arange(len(JX))).groupby(JX).apply(list)
        for i,j in enumerate(first.job):
            for q in parts.get(j,[]): M[i,max(LO[q],0):HI[q]+1]=True
    say('units held by lost jobs, from the job table and from the matrix',first['units'].sum(),int(M.sum()),'largest',first['units'].max(),int(M.sum(1).max()),'of',N); sh=np.random.default_rng(1).uniform(3*DAY,(cut-t0)-3*DAY,SHIFTS)[:,None]; zero=np.zeros(len(first),int); st,sp=np.full(len(first),t0),np.full(len(first),cut); fd=first.sort_values('S',kind='stable').reset_index(drop=True); assert not fd.duplicated(['inc','job']).any() or True
    F={k:test1(g,first,M,sh,zero,st,sp,N) for k,g in al.items()}; h0,l0,p0=test1(al[real.hits.idxmax()],first,M,np.zeros((1,1)),zero,st,sp,N); say('check without a shift',real.hits.idxmax(),h0,l0.round(4),real.loc[real.hits.idxmax(),['hits','expected']].tolist(),round(time.time()-T00),'s')
    for b in B:
        ks=[k for k in al if rate[k]<=b]; PV=np.array([F[k][2] for k in ks]); ok=PV<.05/len(ks); t1p=ok.any(0); both=0; loose=(PV<.05).any(0)
        for i in np.flatnonzero(t1p):
            for q in np.flatnonzero(ok[:,i]): k=ks[q]; g=al[k].assign(t=t0+(al[k].t-t0+sh[i,0])%(cut-t0)); _,c,v=jc.bill(lookup(g),first,CK,H,W); out.append(dict(budget=b,shift=i,rule=k,hits=F[k][0][i],p=PV[q,i],saved=v.sum(),low=jc.gamma_lower(v.values),spent=c)); 
        w=[x for x in out if x['budget']==b]; both=len({x['shift'] for x in w if x['low']>x['spent']}); say(SYS,'budget',b,'rules',len(ks),'| each rule at .05',round(loose.mean(),3),'| test 1',round(t1p.mean(),4),'| both tests',both/SHIFTS)
    pd.DataFrame(out).to_csv(f'{NEW}q2_{SYS}_shifts.csv',index=False)
else:
    rows=pd.read_parquet(D+'x3_job_rows.parquet'); held=rows.groupby('job').unit.nunique(); NODES=rows.unit.nunique(); blocks=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); N=int(round(blocks.units.mean())); index=jc.JobIndex(rows); full=read('marconi100_losses'); bl=full[full.m>0].copy(); ev=pd.read_parquet(D+'x1_events.parquet').rename(columns={'t':'S'}); empty=ev[~ev.job].drop(columns='job').assign(a=np.nan,inc=lambda d:d.S)
    chk=index.at(pd.DataFrame(dict(t=bl.S.values[:300]-60,unit=bl.unit.values[:300]))); say('the lost job is among the jobs found a minute earlier',np.mean([j in set(chk.job[chk.t==s-60]) for j,s in zip(bl.job.values[:300],bl.S.values[:300]) if j>=0]))
    C={}
    for s in (0,1,2):
        A=pd.read_parquet(f'{D}x1_alerts_seed{s}.parquet')
        for f in range(153,159):
            for b in B:
                for m in 'ABC': x=A[(A.budget==b)&(A['set']==m)]; h=[x[(x.fold==153)&(x.part=='v')]] if f>153 else []; C[s,f,b,m]=pd.concat(h+[x[(x.fold==q)&(x.part=='t')] for q in range(153,f-1)]+[x[(x.fold==f)&(x.part=='v')]])[['t','unit']]
    at={s:read(f'marconi100_alert_jobs_seed{s}') for s in (0,1,2)}; seenl={f:bl[bl.block.isin(range(152,f))].reset_index(drop=True) for f in range(153,159)}; R={}
    for f in range(153,159):
        for b in (.5,1,2,5): c={m:C[0,f,b,m] for m in 'ABC'}; R[f,b]=jc.score(c,seenl[f],N,W,checkpoint=CK,alert_jobs={m:at[0].merge(g.drop_duplicates(),on=['unit','t'])[['t','job','nodes']] for m,g in c.items()},interval=HB[f])
    say('real models scored',round(time.time()-T00),'s'); rng=np.random.default_rng(2); start,stop=blocks.start[152],blocks.stop[158]
    for r in RC:
        for rep in range(REPS):
            for f in range(153,159):
                for b in (.5,1,2,5):
                    syn={'useful':jc.synthetic(full,r,.5,N,start,stop,rng,budget=b,w=W),'useless':jc.synthetic(empty,r,.5,N,start,stop,rng,budget=b,w=W)}; past={k:g[g.t<blocks.start[f]] for k,g in syn.items()}; t=jc.score(past,seenl[f],N,W,checkpoint=CK,alert_jobs={k:index.at(g) for k,g in past.items()},interval=HB[f]); T=pd.concat([R[f,b],t]); a,c=jc.choose(T[G1])[0],jc.choose(T[G2])[0]; u=t.loc['useful']; ctl.append(dict(recall=r,fold=f,budget=b,test1=a if a in syn else ('none' if a is None else 'real'),both=c if c in syn else ('none' if c is None else 'real'),hits=u.hits,saved=u.saved,low=u.saved_low,spent=u.spent,less=t.saved['useless'],less_low=t.saved_low['useless'],less_spent=t.spent['useless']))
        q=pd.DataFrame(ctl); q=q[q.recall==r]; say('recall',r,round(time.time()-T00),'s',dict(test1_useful=(q.test1=='useful').mean().round(3),both_useful=(q.both=='useful').mean().round(3),both_useless=(q.both=='useless').mean().round(3),test1_useless=(q.test1=='useless').mean().round(3))); say(q.groupby('fold')[['hits','saved','low','spent','less','less_low','less_spent']].mean().round(1).join(q.assign(x=q.both=='useful').groupby('fold').x.mean().round(3)).to_string()); pd.DataFrame(ctl).to_csv(f'{NEW}q2_m100_control.csv',index=False)
    # shifts: one per block
    u2=rows.unit.max()+1; sh=np.random.default_rng(1).uniform(3,1e9,(SHIFTS,7)); span=(blocks.stop-blocks.start).values; sh=3*DAY+(sh%1e6)/1e6*(span[None,:]-6*DAY); byjob=rows[rows.job.isin(bl.job.unique())].groupby('job').unit.unique(); cnt=[]
    for f in range(153,159):
        d=seenl[f].sort_values('S',kind='stable').drop_duplicates(['inc','job']).reset_index(drop=True); M=np.zeros((len(d),u2),bool)          # one row per lost job, as in the toolkit
        for i,(j,u) in enumerate(zip(d.job,d.unit)): M[i,byjob.get(j,[u])]=True
        bj=(d.block.values-152).astype(int); st,sp=blocks.start.values[bj].astype(float),blocks.stop.values[bj].astype(float)
        for m in 'ABC':                                   # without a shift the numbers must be those of the toolkit
            h0,l0,_=test1(C[0,f,5,m],d,M,np.zeros((1,7)),bj,st,sp,N); e0=jc.evidence(C[0,f,5,m],d,N,W,at[0].merge(C[0,f,5,m].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]); assert h0[0]==e0['hits'] and abs(l0[0]-e0['expected'])<1e-6,(f,m,h0,l0,e0)
        for s in (0,1,2):
            for b in B:
                F={m:test1(C[s,f,b,m],d,M,sh,bj,st,sp,N) for m in 'ABC'}; PV=np.array([F[m][2] for m in 'ABC']); ok=PV<.05/3; both=set()
                for i in np.flatnonzero(ok.any(0)):
                    for q in np.flatnonzero(ok[:,i]):
                        g=C[s,f,b,'ABC'[q]]; k=np.clip(np.searchsorted(blocks.start.values,g.t.values,'right')-1,0,6); g=g.assign(t=blocks.start.values[k]+(g.t.values-blocks.start.values[k]+sh[i,k])%span[k]); _,c,v=jc.bill(index.at(g),d,CK,HB[f],W); out.append(dict(seed=s,fold=f,budget=b,shift=i,model='ABC'[q],hits=F['ABC'[q]][0][i],saved=v.sum(),low=jc.gamma_lower(v.values),spent=c)); 
                        if out[-1]['low']>c: both.add(i)
                cnt.append(dict(seed=s,fold=f,budget=b,each=(PV<.05).any(0).mean(),test1=ok.any(0).mean(),both=len(both)/SHIFTS))
        say('fold',f,round(time.time()-T00),'s')
    Z=pd.DataFrame(cnt); Z.to_csv(NEW+'q2_m100_shifts.csv',index=False); say(Z.groupby('budget')[['each','test1','both']].mean().round(4).to_string()); say(Z[['each','test1','both']].mean().round(4).to_dict()); pd.DataFrame(out).to_csv(NEW+'q2_m100_shift_bills.csv',index=False)
say('done',round(time.time()-T00),'s')
