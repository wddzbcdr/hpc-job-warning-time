"""Exploratory: the interval formula assumes long jobs. Give the risk-adapted intervals one free factor, chosen on the selection period like the single interval, and compare again (averaged failure times).
usage: o5_scaled.py stampede|mira|theta"""
import sys; SYS=sys.argv[1]; W='/tmp/work/code/'
if SYS=='stampede': sys.argv=['x','.3']; src=open(W+'o1_risk_intervals.py').read(); src=src[:src.index("none=np.where(lost,(end-a)")]
else:
    src=open(W+'o4_alcf.py').read(); src=src[:src.index("src=open(CODE+'o1_risk_intervals.py')")]; b=open(W+'o1_risk_intervals.py').read(); src+=b[b.index("new=np.cumsum(has)-1;"):b.index("none=np.where(lost,(end-a)")]
exec(compile(src,'o','exec')); s2=open(W+'o2_why.py').read(); exec(compile(s2[s2.index("def smooth("):s2.index("inc=np.zeros(len(J),int)")],'o2','exec'))
inc=np.zeros(len(J),int); q=np.flatnonzero(lost); inc[q]=jc.incidents(J.S.values[q],30); KS=(.35,.5,.7,1,1.4,2,2.8,4,5.6); used=((np.where(lost,J.S,J.e)-a)/3600*n)
tot=lambda x: (x[0]+x[1])[first].sum()
S={g:smooth(float(g)) for g in (2,3,4,6,8,12,16,24)}; b1=min(S,key=lambda g:tot(S[g])); RES={'single interval':(b1,S[b1])}
def best(lam): X={k:smooth(np.maximum(k*np.sqrt(2*c[jc_]/np.maximum(lam,1e-12)),.5)) for k in KS}; k=min(X,key=lambda k:tot(X[k])); return k,X[k]
RES['cost only (same risk for all)']=best(np.full(NC,lam0)); say('single',b1,round(time.time()-T0),'s')
for nm in ('nodes','elapsed','job','both'):
    ed=edges(SC[nm],NB); nb=len(ed)+1; b=np.where(np.isfinite(SC[nm]),np.searchsorted(ed,SC[nm],'right'),-1); b=np.where(b>=0,nb-1-b,b) if nm=='elapsed' else b
    if nm in ('nodes','elapsed'): RES[nm]=best(risk(b,nb)[0])
    else:
        e=np.bincount(b[cs]+1,weights=w[cs],minlength=nb+1)[1:]; qq=lastcell[lost&first&(ln>0)]; h=np.bincount(b[qq]+1,minlength=nb+1)[1:].astype(float); g=iso(h/np.maximum(e,1e-9),np.maximum(e,1e-9)); v=(np.r_[h.sum()/e.sum(),g][b+1]*n[jc_]).astype('f4'); ed2=edges(v,NB); RES[f'nodes x {nm}']=best(risk(np.searchsorted(ed2,v,'right'),len(ed2)+1)[0])
    say(nm,round(time.time()-T0),'s')
out=[]
for pn,m_ in (('selection',first),('later',late)):
    U=used[m_].sum(); q=np.flatnonzero(lost&m_); ii=pd.factorize(inc[q])[0]; ni=ii.max()+1; ref=RES['single interval'][1]; lr=np.bincount(ii,ref[1][q],ni); B=rng.integers(0,ni,(2000,ni))
    for name,(k,(ckp,ls)) in RES.items(): lp=np.bincount(ii,ls[q],ni); bb=1-(ckp[m_].sum()+lp[B].sum(1))/(ref[0][m_].sum()+lr[B].sum(1)); out.append(dict(system=SYS,period=pn,policy=name,factor=k,spent=100*ckp[m_].sum()/U,lost=100*ls[m_].sum()/U,saving=1-(ckp[m_].sum()+lp.sum())/(ref[0][m_].sum()+lr.sum()),lo=np.quantile(bb,.025),hi=np.quantile(bb,.975)))
O=pd.DataFrame(out); O.to_csv(f'/tmp/work/o5_{SYS}.csv',index=False); say(O.round(3).to_string(index=False))
