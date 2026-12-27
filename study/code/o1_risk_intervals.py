"""Addendum O on Stampede: what is it worth to know which job is at risk? Checkpoint intervals set from a calibrated risk score, compared with one interval for all jobs.
Calibration and choices on the selection period, results for jobs that started later. usage: o1_risk_intervals.py [share of memory written]"""
import sys, glob, numpy as np, pandas as pd, time
from scipy.stats import norm
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc; MAIN=int(hours('stampede'))      # interval of the main analysis
T0=time.time(); say=lambda *x: print(*x,flush=True); SH=float(sys.argv[1]) if len(sys.argv)>1 else .3; P='/tmp/work/fresco/'; G=1800.; NB=10; rng=np.random.default_rng(0)
CK=jc.checkpoint_minutes(32,1,150,share=SH); slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).slot; t0,t1=float(slots.min()*600),float(slots.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0)
# jobs with at least one scored half hour, and all their NODE_FAIL losses
J=pd.read_parquet(P+'S_all.parquet',columns=['jid','a','e','nh','st','last']); J['last']=J.groupby('jid')['last'].transform('max'); J=J.drop_duplicates('jid').sort_values('jid').reset_index(drop=True); J['nodes']=J.nh.fillna(1).clip(lower=1).astype(float); J=J[J.e>J.a]
K=pd.read_parquet(P+'k_losses.parquet').drop_duplicates('job').set_index('job').S; J['lost']=(J.st.astype(str)=='NODE_FAIL'); s=K.reindex(J.jid.values).values; J['S']=np.where(J.lost,np.where(np.isnan(s),J['last'].astype(float),s),np.nan); J['lost']&=J.S>J.a; J=J[(J.a>=c30)].reset_index(drop=True); ids=J.jid.values
parts=[]
for f in sorted(glob.glob(P+'m/score_*.npz')):
    z=np.load(f); t=z['t'].astype('i8'); j=np.searchsorted(ids,z['jid']); j=np.minimum(j,len(ids)-1); ok=ids[j]==z['jid']; key=j[ok].astype('i8')*1000000+(t[ok]//1800); u,ix=np.unique(key,return_inverse=True); n=np.bincount(ix); m={nm:np.bincount(ix,weights=np.mean([z[f'{nm}|{s}'][ok] for s in (0,1,2)],axis=0))/n for nm in ('usage','job','both')}; parts.append(pd.DataFrame(dict(key=u,**{k:v.astype('f4') for k,v in m.items()})))
R=pd.concat(parts,ignore_index=True); del parts; R=R.groupby('key',sort=True).mean() if R.key.duplicated().any() else R.set_index('key').sort_index(); rj,rs=R.index.values//1000000,R.index.values%1000000; has=np.zeros(len(J),bool); has[np.unique(rj)]=True; say('job half-hours with a score',len(R),'jobs',int(has.sum()),'of',len(J),round(time.time()-T0),'s')
new=np.cumsum(has)-1; J=J[has].reset_index(drop=True); rj=new[rj]; end=np.where(J.lost,J.S,J.e); k0=np.ceil(J.a.values/G).astype('i8'); k0+=(k0*G<=J.a.values); k1=np.floor(end/G).astype('i8'); k1-=(k1*G>=end); ln=np.maximum(k1-k0+1,0)
o=np.argsort(-ln,kind='stable'); inv=np.empty_like(o); inv[o]=np.arange(len(o)); J=J.iloc[o].reset_index(drop=True); ln,k0,end=ln[o],k0[o],end[o]; rj=inv[rj]; a=J.a.values.astype(float); n=J.nodes.values; c=np.asarray(CK(n),float)/60; lost=J.lost.values; late=a>=cut; first=(end<cut); off=np.r_[0,np.cumsum(ln)]; NC=off[-1]; mx=int(ln.max()); say('cells',NC,'longest job',mx,'lost jobs selection/later',int((lost&first).sum()),int((lost&late).sum()),'nodes hit',int(n[lost&late].sum()))
m=(rs>=k0[rj])&(rs-k0[rj]<ln[rj]); pos=off[rj[m]]+(rs[m]-k0[rj[m]]); src=np.full(NC,-1,'i4'); src[pos]=np.flatnonzero(m); st=np.repeat(off[:-1],ln); idx=np.where(src>=0,np.arange(NC),-1); idx=np.maximum.accumulate(idx); known=idx>=st; row=np.where(known,src[np.maximum(idx,0)],-1); del src,idx
jc_=np.repeat(np.arange(len(J),dtype='i4'),ln); step=(np.arange(NC)-st).astype('i4'); del st; w=n[jc_]*.5; cs,cl=first[jc_],late[jc_]; lastcell=np.where(ln>0,off[1:]-1,-1)
SC={nm:np.where(known,R[nm].values[np.maximum(row,0)],np.nan).astype('f4') for nm in ('usage','job','both')}; SC['nodes']=n[jc_].astype('f4'); SC['elapsed']=((k0[jc_]+step)*G-a[jc_]).astype('f4'); del row,R
lam0=n[lost&first].sum()/(w[cs].sum()+0); say('mean risk per hour (selection)',lam0,'later',n[lost&late].sum()/w[cl].sum(),round(time.time()-T0),'s')
def iso(y,x):
    v=[[a_,b_,1] for a_,b_ in zip(y,x)]; r=[]
    for q in v:
        r.append(q)
        while len(r)>1 and r[-2][0]>r[-1][0]: b=r.pop(); z=r.pop(); r.append([(z[0]*z[1]+b[0]*b[1])/(z[1]+b[1]),z[1]+b[1],z[2]+b[2]])
    return np.concatenate([[q[0]]*q[2] for q in r])
def edges(v,nb):
    k=cs&np.isfinite(v); x,ww=v[k],w[k]; i=np.argsort(x); cw=np.cumsum(ww[i]); return np.unique(x[i][np.searchsorted(cw,cw[-1]*np.arange(1,nb)/nb)])
def risk(b,nb,mono=True):
    '''risk per hour of every cell from its group b (-1: no score yet)'''
    e=np.bincount(b[cs]+1,weights=w[cs],minlength=nb+1)[1:]; q=lastcell[lost&first&(ln>0)]; h=np.bincount(b[q]+1,weights=n[lost&first&(ln>0)],minlength=nb+1)[1:]; r=np.where(e>0,h/np.maximum(e,1e-9),0); g=iso(r,np.maximum(e,1e-9)) if mono else r; return np.r_[lam0,g][b+1],pd.DataFrame(dict(group=range(nb),node_hours=e,nodes_hit=h,risk=r,used=g))
def auc(v,m,lm):
    '''hit node-weighted jobs against random node-hours'''
    k=m&np.isfinite(v); x=v[k]; i=np.argsort(x); x=x[i]; cw=np.r_[0,np.cumsum(w[k][i],dtype=float)]; q=lastcell[lost&lm&(ln>0)]; y=v[q]; g=np.isfinite(y); r=(cw[np.searchsorted(x,y[g],'left')]+cw[np.searchsorted(x,y[g],'right')])/2/cw[-1]; return np.average(r,weights=n[lost&lm&(ln>0)][g])
act=np.searchsorted(-ln,-np.arange(1,mx+1),'right')            # number of jobs still running at each step
def run(tau,force=None):
    '''tau: hours, one number, one per cell or None; returns checkpoint node-hours and lost node-hours of every job'''
    u=a.copy(); k=np.zeros(len(J)); one=np.isscalar(tau)
    for s in range(mx):
        z=act[s]; t=(k0[:z]+s)*G; d=(t-u[:z])>=((tau if one else tau[off[:z]+s])*3600-1e-6)
        if force is not None: d|=force[off[:z]+s]
        if d.any(): i=np.flatnonzero(d); k[i]+=1; u[i]=t[i]
    return k*c*n,np.where(lost,(end-u)/3600*n,0)
none=np.where(lost,(end-a)/3600*n,0); used=((np.where(lost,J.S,J.e)-a)/3600*n); per=dict(selection=first,later=late); grid=[.5,1,1.5,2,3,4,6,8,12,16,24,36,48]; singles={g:run(float(g)) for g in grid}; W1={g:(x[0]+x[1])[first].sum() for g,x in singles.items()}; best=min(W1,key=W1.get); say('best single interval (h)',best,{g:round(v) for g,v in W1.items()},round(time.time()-T0),'s')
res={'no checkpoint':(np.zeros(len(J)),none),f'single {best} h':singles[best],f'single {MAIN} h':singles[MAIN]}; TAB=[]; AUC={}
def policy(name,lam,force=None): tau=np.maximum(np.sqrt(2*c[jc_]/np.maximum(lam,1e-12)),.5); res[name]=run(tau,force); return tau
for nm in ('nodes','elapsed','usage','job','both'):
    ed=edges(SC[nm],NB); b=np.where(np.isfinite(SC[nm]),np.searchsorted(ed,SC[nm],'right'),-1); lam,tb=risk(b,len(ed)+1,mono=nm!='elapsed'); 
    if nm=='elapsed': lam,tb=risk((len(ed)-b),len(ed)+1)            # risk falls with age: monotone in the other direction
    TAB.append(tb.assign(score=nm)); AUC[nm]=[auc(SC[nm]*(-1 if nm=='elapsed' else 1),m_,l_) for m_,l_ in ((cs,first),(cl,late))]; tau=policy(nm,lam); BOTH=(tau if nm=='both' else None)
    say(nm,'done',round(time.time()-T0),'s')
e1,e2=edges(SC['nodes'],5),edges(SC['elapsed'],5); b=np.searchsorted(e1,SC['nodes'],'right')*(len(e2)+1)+np.searchsorted(e2,SC['elapsed'],'right'); lam,tb=risk(b,(len(e1)+1)*(len(e2)+1),mono=False); TAB.append(tb.assign(score='nodes x elapsed')); policy('nodes x elapsed',lam)
al=pd.read_pickle(P+'m2_alerts.pkl')['later']; ch=pd.read_csv(P+'m2_choice.csv'); ch=ch[(ch.standard=='test 1')&(ch.budget==5)&(ch.pick!='none')]; jid=pd.Series(np.arange(len(J)),index=J.jid.values)
for r in ch.itertuples():
    x=al[f'{r.seed}|5|{r.pick}']; j=jid.reindex(x.job.values); q=j.notna().values; j=j.values[q].astype(int); s_=np.floor(x.t.values[q]/G).astype('i8')-k0[j]; g=(s_>=0)&(s_<ln[j]); f=np.zeros(NC,bool); f[off[j[g]]+s_[g]]=True; res[f'both + alerts of seed {r.seed}']=run(BOTH,f); res[f'single + alerts of seed {r.seed}']=run(float(best),f)
inc=np.zeros(len(J),int); q=np.flatnonzero(lost); inc[q]=jc.incidents(J.S.values[q],30); out=[]
for pn,m_ in per.items():
    U=used[m_].sum(); q=np.flatnonzero(lost&m_); ii=pd.factorize(inc[q])[0]; ni=ii.max()+1; ref=res[f'single {best} h']; lr=np.bincount(ii,ref[1][q],ni); B=rng.integers(0,ni,(2000,ni))
    for name,(ckp,ls) in res.items():
        lp=np.bincount(ii,ls[q],ni); r=1-(ckp[m_].sum()+lp.sum())/(ref[0][m_].sum()+lr.sum()); bb=1-(ckp[m_].sum()+lp[B].sum(1))/(ref[0][m_].sum()+lr[B].sum(1)); A=AUC.get(name,[np.nan]*2)[0 if pn=='selection' else 1]; out.append(dict(period=pn,policy=name,spent=100*ckp[m_].sum()/U,lost=100*ls[m_].sum()/U,total=100*(ckp[m_].sum()+ls[m_].sum())/U,saving=r,lo=np.quantile(bb,.025),hi=np.quantile(bb,.975),auc=A,formula=1-np.exp(-norm.ppf(A)**2/4) if A>=.5 else np.nan,ceiling=1-np.sqrt(2*(1-A)) if A>=.5 else np.nan,incidents=ni,lost_jobs=len(q)))
O=pd.DataFrame(out); O.to_csv(f'/tmp/work/new/learned/o1_stampede_{SH}.csv',index=False); pd.concat(TAB).to_csv(f'/tmp/work/new/learned/o1_stampede_risk_{SH}.csv',index=False); say(O.round(4).to_string(index=False)); say(pd.concat(TAB)[lambda d:d.score.isin(['both','job','nodes','elapsed'])].round(6).to_string(index=False)); say('seconds',round(time.time()-T0))
