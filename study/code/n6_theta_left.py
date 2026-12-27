"""Exploratory: position of the Theta losses within the requested time, against the matched controls; and the time signal without losses near the limit"""
import sys; sys.argv=['x','theta','wall']; src=open('/tmp/work/code/n1_who_when.py').read(); exec(compile(src[:src.index("for nm,s in NAMES:\n    v=load")],'n1','exec'))
L['el']=(L.S-L.a)/3600; L['left']=L.wall/3600-L.el; L['frac']=L.el/(L.wall/3600)
Q['wall']=jw[Q.job.values]; Q['left']=(Q.wall-(Q.S-Q.a))/3600; Q['frac']=(Q.S-Q.a)/Q.wall; Q['nodes']=jn[Q.job.values]; Q['end']=je[Q.job.values]-ja[Q.job.values]
for late in (False,True):
    a=L[(L.late==late)&(L.el>=3)]; b=Q[(Q.late==late)&((Q.S-Q.a)>=3*3600)]; b=b[b.id.isin(a.index)]
    print('later' if late else 'selection','losses',len(a),'hours left at S, quantiles 5 25 50 75 95: losses',a.left.quantile([.05,.25,.5,.75,.95]).round(2).tolist(),'controls',b.left.quantile([.05,.25,.5,.75,.95]).round(2).tolist()); print('   share within 0.5 h of the limit: losses',round((a.left<.5).mean(),3),'controls',round((b.left<.5).mean(),3),' ratio used/requested median',round(a.frac.median(),3),round(b.frac.median(),3))
W={}
for nm in ('job','both','hw'):
    wr=[];wk=[]
    for s in (0,1,2): v=load(nm,s); wr.append(when(R,look(v,R))); wk.append(when(K,look(v,K)))
    wr,wk=pd.concat(wr,axis=1).mean(axis=1),pd.concat(wk,axis=1).mean(axis=1); W[nm]=(wr,wk)
    d=pd.DataFrame(dict(w=wr,age=wk.groupby(meta_K.id.reindex(wk.index).values).mean())).dropna(); d['x']=d.w-d.age; d=d.join(L[['late','el','left','nodes','wall','S','frac']]); d=d[d.late]
    print(nm,'later excess by hours left',d.groupby(pd.cut(d.left,[-1,.5,2,6,30])).x.agg(['size','mean']).round(3).to_dict('index')); print('   by age',d.groupby(pd.cut(d.el,[0,4,6,12,30])).x.agg(['size','mean']).round(3).to_dict('index')); print('   by nodes',d.groupby(pd.cut(d.nodes,[0,512,1024,2048,5000])).x.agg(['size','mean']).round(3).to_dict('index')); print('   by quarter of the later period',d.groupby(pd.qcut(d.S,4,labels=False)).x.agg(['size','mean']).round(3).to_dict('index')); print('   by requested hours',d.groupby(pd.cut(d.wall/3600,[0,6.1,12.1,23,30])).x.agg(['size','mean']).round(3).to_dict('index'))
