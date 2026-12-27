"""Addendum R: can a warning help the NEXT job? After an alert the unit takes no new job for D hours. An interrupted job is kept away if its failing unit had an alert in [start - D, start).
Test 1: incidents kept away against the same alert times on random units. Test 2: lower limit of the lost work avoided (beyond the last scheduled checkpoint) > node-hours of jobs that started on the unit while it would have been out of service.
Candidates: the real ones of the main analysis, and a rule without telemetry (quarantine): the failing unit is taken out for D hours after every failure that interrupted a job.
usage: r1_nextjob.py mira|theta|stampede|m100 [D hours, comma separated]"""
import sys, json, glob, time, contextlib, io, numpy as np, pandas as pd
from numba import njit
from scipy.stats import poisson
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
SYS=sys.argv[1]; DD=[float(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else [24.]; D='/tmp/work/'; O=D+'anyunit/'; W=jc.Window(); B=(.1,.25,.5,1,2,5); DAY=86400.; say=lambda *x: print(*x,flush=True); H=hours(SYS)*3600.; NEW=D+'new/anyunit/'; T00=time.time()
CK=cost(SYS); HS=H
@njit
def merged_windows(t,u,d):
    '''alerts sorted by unit and time -> union of the windows [t, t+d) per unit: start, stop, unit'''
    s=np.empty(len(t)); e=np.empty(len(t)); w=np.empty(len(t),np.int64); k=-1
    for i in range(len(t)):
        if k>=0 and w[k]==u[i] and t[i]<=e[k]: e[k]=max(e[k],t[i]+d)
        else: k+=1; s[k],e[k],w[k]=t[i],t[i]+d,u[i]
    return s[:k+1],e[:k+1],w[:k+1]
@njit
def displaced(s,e,w,ptr,a,z,size):
    '''node-hours that jobs started inside a window spend on the unit until the window ends; jobs of a unit sorted by start'''
    h=0.
    for i in range(len(s)):
        lo,hi=ptr[w[i]],ptr[w[i]+1]; k=lo+np.searchsorted(a[lo:hi],s[i],'left')
        while k<hi and a[k]<e[i]: h+=max(0.,min(z[k],e[i])-a[k])*size[k]/3600; k+=1
    return h
class Units:
    '''jobs per unit: unit, a, e, nodes of the job that sit on the unit (size)'''
    def __init__(s,unit,a,e,size,n): o=np.lexsort((a,unit)); s.a,s.e,s.size=a[o].astype(float),e[o].astype(float),size[o].astype(float); s.ptr=np.searchsorted(unit[o],np.arange(n+1)); s.n=n
def lost(L): n=L.nodes.values.astype(float); S,a=L.S.values.astype(float),L.a.values.astype(float); c=np.asarray(CK(n),float)*60; last=a+np.floor(np.maximum(S-c-a,0)/H)*H; return n*(S-last)/3600,n*(S-a)/3600
def evaluate(al,L,N,X,d,lo=None,hi=None):
    '''al: t, unit (allocation unit) sorted or not; L: one row per lost job with a, S, unit, nodes, inc'''
    t,u=al.t.values.astype(float),al.unit.values.astype(np.int64); o=np.lexsort((t,u)); t,u=t[o],u[o]; ts=np.sort(t); a=L.a.values.astype(float); key=u*1e11+t; k0=L.unit.values*1e11; hit=np.searchsorted(key,k0+a,'left')>np.searchsorted(key,k0+a-d*3600,'left'); n=np.searchsorted(ts,a,'left')-np.searchsorted(ts,a-d*3600,'left'); p=1-(1-1/N)**n; inc=L.inc.values
    h=len(np.unique(inc[hit])); lam=float((1-pd.Series(np.log1p(-np.minimum(p,1-1e-12))).groupby(inc).sum().pipe(np.exp)).sum()) if len(L) else 0.; v,full=lost(L); s=pd.Series(np.where(hit,v,0.)).groupby(inc).sum().values; f=pd.Series(np.where(hit,full,0.)).groupby(inc).sum().values; s_,e_,w_=merged_windows(t,u,d*3600.) if len(t) else (np.empty(0),np.empty(0),np.empty(0,np.int64)); cost=displaced(s_,e_,w_,X.ptr,X.a,X.e,X.size) if len(t) else 0.
    return dict(alerts=len(t),windows=len(s_),hits=h,jobs=int(hit.sum()),expected=lam,p=float(poisson.sf(h-1,lam)) if h else 1.,saved=s.sum(),low=jc.gamma_lower(s) if len(s) else 0.,saved_nockpt=f.sum(),displaced=cost,incidents=L.inc.nunique(),lost=v.sum())
def choice(T,ks):
    q=T.loc[ks]; g1=q[(q.hits>0)&(q.p<.05/len(ks))]; g2=g1[g1.low>g1.displaced]; best=lambda x: x.sort_values('hits',ascending=False).index[0] if len(x) else 'none'; return best(g1),best(g2)
out=[]; quar=[]
if SYS in ('mira','theta'):
    meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut,N0=meta['t0'],meta['t1'],meta['cut'],int(meta['n_units'])
    with contextlib.redirect_stdout(io.StringIO()):
        if SYS=='mira': s=open(D+'code/m11_value.py').read(); exec(s[:s.index('@njit')]); s=open(D+'code/g14_gate_mira.py').read(); i=s.index('@njit'); exec(s[i:s.index('def actions(')])
        else: s=open(D+'code/g13_gate_theta.py').read(); i=s.index("J=pd.read_parquet('/tmp/alcf"); from numba import njit as nj; exec(s[i:s.index("cutd=R[")])
    JB=pd.read_parquet(f'{O}{SYS}_jobs.parquet'); L=pd.read_parquet(f'{O}{SYS}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values); A=pd.read_parquet(f'{O}{SYS}_alerts.parquet',columns=['rule','t','unit']); B=(.1,.25,.5,1,2,5)
    if SYS=='mira':
        mid=sorted({m for l in U.values() for m in l}) if isinstance(U,dict) else None; n_mid=max(mid)+1; b2=np.asarray(b2m); ln=[np.unique(np.fromiter(U[l],int)) for l in J.LOCATION]; cnt=np.array([len(x) for x in ln]); unit=np.concatenate(ln); r=np.repeat(np.arange(len(JB)),cnt); X=Units(unit,JB.a.values[r],JB.e.values[r],np.minimum(JB.nodes.values/cnt,512)[r],n_mid); A['unit']=b2[A.unit.values]; L['unit']=b2[L.unit.values]; N=len(mid); say('midplanes',N,'largest id',n_mid-1)
    else:
        ok_=(HI>=LO)&(LO>=0)&(HI<8000); say('location parts dropped',int((~ok_).sum()),'of',len(ok_)); lo_,hi_,JX=LO[ok_],HI[ok_],JX[ok_]; cnt=(hi_-lo_+1); unit=np.concatenate([np.arange(x,y+1) for x,y in zip(lo_,hi_)]); r=np.repeat(JX,cnt); g=unit<8000; X=Units(unit[g],JB.a.values[r[g]],JB.e.values[r[g]],np.ones(g.sum()),8001); N=N0
    say(SYS,'jobs on units',len(X.a),round(time.time()-T00),'s'); al={k:g for k,g in A.groupby('rule')}; first,later=L[(L.S>=t0)&(L.S<cut)],L[(L.S>=cut)&(L.S<t1)]; sel={k:g[(g.t>=t0)&(g.t<cut)] for k,g in al.items()}; lat={k:g[(g.t>=cut-7*DAY)&(g.t<t1)] for k,g in al.items()}; rate={k:jc.notifications(g.t.values,W)/((cut-t0)/DAY) for k,g in sel.items()}; ks=[k for k in sel if rate[k]<=5]
    for d in DD:
        T=pd.DataFrame({k:evaluate(sel[k],first,N,X,d) for k in ks}).T; T.to_csv(f'{NEW}r1_{SYS}_rules_{d:g}h.csv')
        for b in B:
            q=[k for k in ks if rate[k]<=b]; a1,a2=choice(T,q)
            for std,k in (('test 1',a1),('both',a2)): x=evaluate(lat[k],later,N,X,d) if k!='none' else {}; out.append(dict(system=SYS,hours=d,budget=b,candidates=len(q),standard=std,pick=k,**({'sel_'+c:T.loc[k,c] for c in ('hits','expected','p','saved','low','displaced')} if k!='none' else {}),**{'later_'+c:v for c,v in x.items()}))
        if d==24: say('rules with the smallest p (next job)'); say(T.sort_values('p')[['alerts','hits','expected','p','saved','low','saved_nockpt','displaced']].head(10).astype(float).round(4).to_string()); say('pass test 2',int((T.low>T.displaced).sum()),'of',len(T))
        q=L[['E','unit']].rename(columns={'E':'t'})
        for nm,l,h,LL in (('selection',t0,cut,first),('later',cut,t1,later)): quar.append(dict(system=SYS,hours=d,period=nm,**evaluate(q[(q.t>=l-(7*DAY if nm=='later' else 0))&(q.t<h)],LL,N,X,d)))
elif SYS=='stampede':
    P=D+'fresco/'; J=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e']).drop_duplicates(['jid','host']); X=Units(J.host.values.astype(np.int64),J.a.values,J.e.values,np.ones(len(J)),int(J.host.max())+1); sl=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(sl.index.min()*600),float(sl.index.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0); N=int(sl[(sl.index*600>=c30)&(sl.index*600<cut)].median()); K=pd.read_parquet(P+'k_losses.parquet').sort_values('S').drop_duplicates('job'); K['inc']=jc.incidents(K.S.values); z=pd.read_pickle(P+'m2_alerts.pkl')
    say('hosts',N,'jobs on hosts',len(X.a),round(time.time()-T00),'s')
    for d in DD:
        first,later=K[(K.S>=c30)&(K.S<cut)],K[(K.S>=cut)&(K.S<t1)]; T=pd.DataFrame({k:evaluate(g,first,N,X,d) for k,g in z['cand'].items()}).T; T.to_csv(f'{NEW}r1_stampede_rules_{d:g}h.csv')
        for s in (0,1,2):
            for b in B:
                q=[f'{s}|{b}|{m}' for m in ('usage','job','both')]; a1,a2=choice(T,q)
                for std,k in (('test 1',a1),('both',a2)): x=evaluate(z['later'][k],later,N,X,d) if k!='none' else {}; out.append(dict(system=SYS,hours=d,budget=b,seed=s,candidates=3,standard=std,pick=k,**({'sel_'+c:T.loc[k,c] for c in ('hits','expected','p','saved','low','displaced')} if k!='none' else {}),**{'later_'+c:v for c,v in x.items()}))
        if d==24: say(T.sort_values('p')[['alerts','hits','expected','p','saved','low','saved_nockpt','displaced']].head(8).astype(float).round(4).to_string())
        q=K[['e','unit']].rename(columns={'e':'t'})
        for nm,l,h,LL in (('selection',t0,cut,K[(K.S>=t0)&(K.S<cut)]),('later',cut,t1,later)): quar.append(dict(system=SYS,hours=d,period=nm,**evaluate(q[(q.t>=l-(7*DAY if nm=='later' else 0))&(q.t<h)],LL,N,X,d)))
else:
    rows=pd.read_parquet(D+'x3_job_rows.parquet'); X=Units(rows.unit.values.astype(np.int64),rows.a.values,rows.e.values,np.ones(len(rows)),int(rows.unit.max())+1); blocks=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); N=int(round(blocks.units.mean())); bl=pd.read_parquet(D+'x1_busy_losses.parquet'); miss=bl.job<0; bl.loc[miss,'job']=-2-np.arange(miss.sum()); bl=bl.sort_values('S'); one=bl.drop_duplicates(['job']).copy(); one['inc']=jc.incidents(one.S.values); NODES=rows.unit.nunique(); say('nodes',NODES,'scorable',N,'losses',len(bl),'jobs',len(one),'incidents',one.inc.nunique(),round(time.time()-T00),'s')
    for d in DD:
        for s in (0,1,2):
            A=pd.read_parquet(f'{D}x1_alerts_seed{s}.parquet')
            for f in range(153,159):
                H=hours('m100',block=f)*3600.                      # interval from the data before the block
                hist=bl[bl.block.isin(range(152,f))].copy(); hist['inc']=jc.incidents(hist.S.values) if len(hist) else []; now=bl[bl.block==f].copy(); now['inc']=jc.incidents(now.S.values) if len(now) else []
                for b in B:
                    c={}
                    for m in 'ABC': x=A[(A.budget==b)&(A['set']==m)]; h=[x[(x.fold==153)&(x.part=='v')]] if f>153 else []; c[m]=pd.concat(h+[x[(x.fold==q)&(x.part=='t')] for q in range(153,f-1)]+[x[(x.fold==f)&(x.part=='v')]])[['t','unit']]
                    T=pd.DataFrame({m:evaluate(g,hist,N,X,d) for m,g in c.items()}).T; a1,a2=choice(T,list('ABC'))
                    for std,k in (('test 1',a1),('both',a2)): x=evaluate(A[(A.budget==b)&(A['set']==k)&(A.fold==f)&(A.part=='t')][['t','unit']],now,N,X,d) if k!='none' and len(now) else {}; out.append(dict(system=SYS,hours=d,budget=b,seed=s,fold=f,candidates=3,standard=std,pick=k,**({'sel_'+c_:T.loc[k,c_] for c_ in ('hits','expected','p','saved','low','displaced')} if k!='none' else {}),**{'later_'+c_:v for c_,v in x.items()}))
                    if d==24 and s==0 and f==158 and b in (1,5): say('fold',f,'budget',b); say(T[['alerts','hits','expected','p','saved','low','displaced']].astype(float).round(3).to_string())
        H=HS; t0,t1=float(bl.S.min()),float(bl.S.max())+1; cut=t0+.6*(t1-t0); q=bl[['S','unit']].rename(columns={'S':'t'}); q['t']+=600.; per=bl.copy(); per['inc']=jc.incidents(per.S.values)
        for nm,l,h in (('selection',t0,cut),('later',cut,t1)): LL=per[(per.S>=l)&(per.S<h)]; quar.append(dict(system=SYS,hours=d,period=nm,**evaluate(q[(q.t>=l-(7*DAY if nm=='later' else 0))&(q.t<h)],LL,NODES,X,d)))
R=pd.DataFrame(out); R.to_csv(f'{NEW}r1_{SYS}_choice.csv',index=False); Q=pd.DataFrame(quar); Q.to_csv(f'{NEW}r1_{SYS}_quarantine.csv',index=False)
for (d,std),g in R.groupby(['hours','standard']): say(SYS,f'{d:g} h',std,'deploys',int((g.pick!='none').sum()),'of',len(g),'| later hits',g.get('later_hits',pd.Series(dtype=float)).sum(),'expected',round(float(g.get('later_expected',pd.Series(dtype=float)).sum()),1),'saved',round(float(g.get('later_saved',pd.Series(dtype=float)).sum())),'displaced',round(float(g.get('later_displaced',pd.Series(dtype=float)).sum())))
say(R[(R.pick!='none')&(R.hours==24)].round(3).to_string(index=False)[:6000]); say('quarantine after a failure'); say(Q.round(3).to_string(index=False)); say(round(time.time()-T00),'s')
