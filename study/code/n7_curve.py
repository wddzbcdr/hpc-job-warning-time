"""Exploratory figure data: score of the failing unit against other busy units at the same time, by hours before the loss, for the lost jobs and for matched jobs that did not fail.
usage: n7_curve.py stampede|mira|theta"""
import sys; SYS_=sys.argv[1]; src=open('/tmp/work/code/n1_who_when.py').read(); sys.argv=['x',SYS_]; exec(compile(src[:src.index('def when(X,s):')],'n1','exec'))
BINS=np.array([0,.25,1.5,3,6,12,24])*60; NM='both'; out=[]
def pct(X):
    X=X[(X.lead>=0)&(X.lead<=1440)].reset_index(drop=True)
    if SYS=='stampede': a_,b_=np.searchsorted(ss,slot[X.row.values],'left'),np.searchsorted(ss,slot[X.row.values],'right'); oth=so[(a_[:,None]+(rng.random((len(X),200))*(b_-a_)[:,None]).astype('i8'))]; sm=h[oth]==h[X.row.values][:,None]
    else: oth=rng.integers(0,int(z['NU']),(len(X),200)); sm=oth==X.unit.values[:,None]
    P_=[]
    for s in (0,1,2):
        v=load(NM,s)
        if SYS=='stampede': hs=v[X.row.values]; o=np.where(sm,np.nan,v[oth])
        else: hs=np.asarray(v[X.h.values-HF,X.unit.values],float); o=np.where(sm,np.nan,np.asarray(v[(X.h.values-HF)[:,None],oth],float))
        f=np.isfinite(o); P_.append((((o<hs[:,None])&f).sum(1)+.5*((o==hs[:,None])&f).sum(1))/f.sum(1)); del v
    X['pct']=np.mean(P_,axis=0); X['bin']=np.digitize(X.lead,BINS,right=False)-1; X.loc[X['bin']>5,'bin']=5; return X
RR,KK=pct(R),pct(K); start=RR.groupby('pid').lead.max(); long_=set(start[start>=12*60].index)
for late in (False,True):
    for who,X in (('lost',RR),('not lost',KK)):
        X_=X[X.late==late]; k='pid' if who=='lost' else 'id'
        for sub in ('all','ran 12 h'):
            Y=X_ if sub=='all' else X_[X_[k].isin(long_)]
            for b in range(6):
                q=Y[Y['bin']==b]
                if not len(q): continue
                m,lo,hi,n_=mean_ci(q.groupby(k).pct.mean().values,q.groupby(k).inc.first().values); out.append(dict(system=SYS,period='later' if late else 'selection',jobs=who,subset=sub,from_h=BINS[b]/60,to_h=BINS[b+1]/60,value=m,lo=lo,hi=hi,incidents=n_))
O=pd.DataFrame(out); O.to_csv(D+f'n7_{SYS}.csv',index=False); print(O[O.period=='later'].round(3).to_string(index=False))
