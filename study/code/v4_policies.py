"""What would help running jobs most? Node-hours lost to node failures and spent on checkpoints under five policies.
Intervals and rates are set on the first 60% of the period, results are for the last 40%. usage: v4_policies.py [share of memory written]"""
import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SH=float(sys.argv[1]) if len(sys.argv)>1 else .3; D='/tmp/work/'; LEAD=.25; T=np.r_[.25,.5,.75,1,1.5,2,3,4,6,8,12,16,24,36,48,1e9]; out=[]
CK=dict(Marconi100=jc.checkpoint_minutes(320,2,np.inf,share=SH),Mira=jc.checkpoint_minutes(16,4,240,share=SH,nodes_per_link=128),Theta=jc.checkpoint_minutes(208,1,172,share=SH),Stampede=jc.checkpoint_minutes(32,1,150,share=SH))
def load(s):
    if s=='Marconi100': J=pd.read_parquet(D+'x3_jobs_all.parquet'); L=pd.concat([pd.read_parquet(D+'x1_busy_losses.parquet'),pd.read_parquet(D+'x1_job_losses.parquet')]); L=L[L.a.notna()].assign(k=lambda d:d.a.round()).sort_values('S').drop_duplicates(['k','nodes'])
    elif s=='Stampede': J=pd.read_parquet(D+'fresco/S_all.parquet',columns=['jid','a','e','nh','st','last']); J['last']=J.groupby('jid')['last'].transform('max'); J=J.drop_duplicates('jid').rename(columns={'nh':'nodes'}); J['nodes']=J.nodes.fillna(1).clip(lower=1); K=pd.read_parquet(D+'fresco/k_losses.parquet').drop_duplicates('job').set_index('job').S; L=J[J.st=='NODE_FAIL'].copy(); L['S']=K.reindex(L.jid.values).fillna(pd.Series(L['last'].values.astype(float),index=L.jid.values)).values
    else: J=pd.read_parquet(D+f'x2_{s.lower()}_jobs.parquet'); L=pd.read_parquet(D+f'x2_{s.lower()}_losses.parquet').drop_duplicates(['a','E','nodes'])
    return J[(J.e>J.a)&(J.nodes>0)],L[L.S>L.a]
for s,ck in CK.items():
    J,L=load(s); lo,hi=min(J.a.min(),L.S.min()),max(J.e.max(),L.S.max()); cut=lo+.6*(hi-lo); P={k:((J.e-J.a)[m].values/3600,J.nodes[m].values.astype(float),(L.S-L.a)[q].values/3600,L.nodes[q].values.astype(float)) for k,m,q in (('first',J.a<cut,L.S<cut),('last',J.a>=cut,L.S>=cut))}; C=lambda n: np.asarray(ck(n),float)/60
    def cost(part,tau):
        '''node-hours of checkpoints, node-hours lost; tau: function of the number of nodes'''
        R,n,r,m=P[part]; tj,tl=np.broadcast_to(tau(n),n.shape),np.broadcast_to(tau(m),m.shape); k=np.maximum(np.ceil(R/tj)-1,0); return (k*C(n)*n).sum(),(np.where(tl<1e8,r%tl,r)*m).sum()
    R,n,r,m=P['last']; used=(R*n).sum(); rate=len(P['first'][2])/(P['first'][0]*P['first'][1]).sum(); young=lambda x: np.maximum(np.sqrt(2*C(x)/(rate*np.asarray(x,float))),2*C(x)); best=T[np.argmin([sum(cost('first',lambda x,t=t: np.full(np.shape(x),t))) for t in T])]
    fits=C(m)<=LEAD; alone=np.where(fits,np.maximum(r-LEAD,0),0)*m; none=(r*m).sum(); each=C(m)*m; meanc=(C(n)*n*R*n).sum()/(R*n).sum()          # cost of a false alert: a job hit in proportion to node time
    def row(name,spent,lost): out.append(dict(system=s,policy=name,spent=100*spent/used,lost=100*lost/used,total=100*(spent+lost)/used))
    row('no checkpoint',0,none)
    for name,t in (('every hour',lambda x: np.full(np.shape(x),1.)),(f'best single interval',lambda x: np.full(np.shape(x),best)),('interval by job size',young)): row(name,*cost('last',t))
    row('perfect warnings, 15 min ahead',each[fits&(r>LEAD)].sum(),none-alone.sum())
    for rec,pr in ((.4,.5),(.1,.5),(.4,.05)): row(f'warnings, recall {rec}, precision {pr}',rec*each[fits&(r>LEAD)].sum()+rec*len(m)*(1/pr-1)*meanc,none-rec*alone.sum())
    sp,lo_=cost('last',young); tl=young(m); g=np.where(fits&(r>LEAD),(r-LEAD)%tl,0)*m; row('interval by job size + perfect warnings',sp+each[fits&(r>LEAD)].sum(),lo_-np.minimum(g,(r%tl)*m).sum())
    print(s,'jobs',len(J),'losses first/last',len(P['first'][2]),len(r),'node-hours used in the last part %.3g'%used,'interruptions per million node-hours %.2f'%(1e6*rate),'best single interval h',best,'interval by size, h (10/50/90% of node time)',np.round([np.quantile(np.repeat(young(n)[:200000],1),q) for q in (.1,.5,.9)],1))
O=pd.DataFrame(out); O.to_csv(D+f'v4_policies_{SH}.csv',index=False); print('percent of the node-hours used'); print(O.pivot(index='policy',columns='system',values='total').reindex(O.policy.unique())[list(CK)].round(3).to_string()); print(O[O.system=='Mira'].round(3).to_string(index=False))
