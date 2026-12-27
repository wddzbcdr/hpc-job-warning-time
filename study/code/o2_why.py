"""Exploratory, after addendum O failed: (1) the saving formula with a checkpoint cost that depends on the job, (2) job risk = nodes x risk of one host,
(3) loss averaged over 12 failure times up to 5.5 h earlier, to remove the luck of where the last checkpoint fell."""
import sys; sys.argv=['x','.3']; src=open('/mnt/project-files/paper2/code/o1_risk_intervals.py').read(); exec(compile(src[:src.index("e1,e2=edges(SC['nodes'],5)")],'o1','exec'))
wc=(c*n)[jc_]                       # one checkpoint: the base measure of the corrected formula (a single interval spends in proportion to c n per hour)
def auc_w(v,m,lm,base):
    k=m&np.isfinite(v); x=v[k]; i=np.argsort(x); x=x[i]; cw=np.r_[0,np.cumsum(base[k][i],dtype=float)]; q=lastcell[lost&lm&(ln>0)]; y=v[q]; g=np.isfinite(y); r=(cw[np.searchsorted(x,y[g],'left')]+cw[np.searchsorted(x,y[g],'right')])/2/cw[-1]; return np.average(r,weights=n[lost&lm&(ln>0)][g])
def hell(b,m,lm,base,nb):
    p=np.bincount(b[m]+1,weights=base[m],minlength=nb+1); q=lastcell[lost&lm&(ln>0)]; h=np.bincount(b[q]+1,weights=n[lost&lm&(ln>0)],minlength=nb+1); return 1-np.sqrt(p/p.sum()*h/h.sum()).sum()
def smooth(tau,shifts=12):
    '''checkpoint cost as before; lost work averaged over failure times S, S-0.5 h, ..., S-5.5 h (those after the job start)'''
    u=a.copy(); k=np.zeros(len(J)); one=np.isscalar(tau); acc=np.zeros(len(J)); cnt=np.zeros(len(J)); idx=np.flatnonzero(lost); T=end[idx][:,None]-np.arange(shifts)*1800.; ok=T>a[idx][:,None]; last=np.repeat(a[idx][:,None],shifts,1); jm=np.full(len(J),-1); jm[idx]=np.arange(len(idx))
    for s in range(mx):
        z=act[s]; t=(k0[:z]+s)*G; d=(t-u[:z])>=((tau if one else tau[off[:z]+s])*3600-1e-6)
        if d.any():
            i=np.flatnonzero(d); k[i]+=1; u[i]=t[i]; q=jm[i]; g=q>=0; last[q[g]]=np.where(T[q[g]]>t[i][g][:,None],t[i][g][:,None],last[q[g]])
    loss=np.where(ok,(T-last)/3600,0).sum(1)/ok.sum(1)*n[idx]; r=np.zeros(len(J)); r[idx]=loss; return k*c*n,r
inc=np.zeros(len(J),int); q=np.flatnonzero(lost); inc[q]=jc.incidents(J.S.values[q],30); RES={}
W_={g:(lambda x:(x[0]+x[1])[first].sum())(smooth(float(g))) for g in (2,3,4,6,8,12)}; b1=min(W_,key=W_.get); say('best single, averaged',b1,{k:round(v) for k,v in W_.items()}); RES[f'single {b1} h']=smooth(float(b1)); ROW=[]
def add(name,b,nb,lam): RES[name]=smooth(np.maximum(np.sqrt(2*c[jc_]/np.maximum(lam,1e-12)),.5)); ROW.append(dict(policy=name,**{f'{p}_{k}':v for p,m_,l_ in (('selection',cs,first),('later',cl,late)) for k,v in (('hellinger_nodehours',hell(b,m_,l_,w,nb)),('hellinger_cost',hell(b,m_,l_,wc,nb)))}))
for nm in ('nodes','elapsed','usage','job','both'):
    ed=edges(SC[nm],NB); nb=len(ed)+1; b=np.where(np.isfinite(SC[nm]),np.searchsorted(ed,SC[nm],'right'),-1); b=np.where(b>=0,nb-1-b,b) if nm=='elapsed' else b; lam,_=risk(b,nb); add(nm,b,nb,lam); ROW[-1].update({f'{p}_auc_{k}':auc_w(SC[nm]*(-1 if nm=='elapsed' else 1),m_,l_,bs) for p,m_,l_ in (('selection',cs,first),('later',cl,late)) for k,bs in (('nodehours',w),('cost',wc))})
    if nm in ('usage','job','both'):
        hw=np.full(NC,.5); w0=w; e=np.bincount(b[cs]+1,weights=w[cs],minlength=nb+1)[1:]; qq=lastcell[lost&first&(ln>0)]; h=np.bincount(b[qq]+1,minlength=nb+1)[1:].astype(float); g=iso(h/np.maximum(e,1e-9),np.maximum(e,1e-9)); host=np.r_[h.sum()/e.sum(),g][b+1]; v=(host*n[jc_]).astype('f4'); ed2=edges(v,NB); b2=np.searchsorted(ed2,v,'right'); lam2,_=risk(b2,len(ed2)+1); add(f'nodes x {nm}',b2,len(ed2)+1,lam2); ROW[-1].update({f'{p}_auc_{k}':auc_w(v,m_,l_,bs) for p,m_,l_ in (('selection',cs,first),('later',cl,late)) for k,bs in (('nodehours',w),('cost',wc))})
    say(nm,round(time.time()-T0),'s')
out=[]; per=dict(selection=first,later=late); used=((np.where(lost,J.S,J.e)-a)/3600*n)
for pn,m_ in per.items():
    U=used[m_].sum(); q=np.flatnonzero(lost&m_); ii=pd.factorize(inc[q])[0]; ni=ii.max()+1; ref=RES[f'single {b1} h']; lr=np.bincount(ii,ref[1][q],ni); B=rng.integers(0,ni,(2000,ni))
    for name,(ckp,ls) in RES.items(): lp=np.bincount(ii,ls[q],ni); bb=1-(ckp[m_].sum()+lp[B].sum(1))/(ref[0][m_].sum()+lr[B].sum(1)); out.append(dict(period=pn,policy=name,spent=100*ckp[m_].sum()/U,lost=100*ls[m_].sum()/U,saving=1-(ckp[m_].sum()+lp.sum())/(ref[0][m_].sum()+lr.sum()),lo=np.quantile(bb,.025),hi=np.quantile(bb,.975)))
O=pd.DataFrame(out); T_=pd.DataFrame(ROW); T_.to_csv('/tmp/work/new/learned/o2_formula.csv',index=False); O.to_csv('/tmp/work/new/learned/o2_stampede.csv',index=False); say(O.round(3).to_string(index=False)); say(T_.round(3).to_string(index=False)); q=np.flatnonzero(lost&late); x=pd.Series(RES[f'single {b1} h'][1][q]).groupby(inc[q]).sum().sort_values(ascending=False); say('later incidents: share of lost work in the largest 1, 5, 10',(x.cumsum()/x.sum()).iloc[[0,4,9]].round(3).tolist(),'of',len(x))
