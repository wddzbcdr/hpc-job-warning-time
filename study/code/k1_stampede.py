"""Addendum J, section K: do rules that pass both tests in the first 60% of the Stampede records still help in the last 40%?
Uses the toolkit unchanged. usage: k1_stampede.py [shifts] [system GB/s]"""
import sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc
SHIFTS=int(sys.argv[1]) if len(sys.argv)>1 else 100; BW=float(sys.argv[2]) if len(sys.argv)>2 else 150.; P='/tmp/work/fresco/'; DAY=86400.; B=(.1,.25,.5,1,2,5); W=jc.Window(); CK=jc.checkpoint_minutes(32,1,BW,share=.3)
d=pd.read_parquet(P+'S_all.parquet').rename(columns={'host':'unit','jid':'job','nh':'nodes'}); d['nodes']=d.nodes.fillna(1).clip(lower=1)
nf=d[d.st=='NODE_FAIL'].copy(); g=nf.groupby('job')['last'].agg(['max','size']); nf=nf.join(g,on='job'); one=nf.nodes==1; vis=(nf.D>=12)&(((nf['max']-nf['last'])>=600)|(nf['size']==1)); L=nf[one|vis].copy(); L['S']=L['last'].astype(float)
print('NODE_FAIL jobs with samples',nf.job.nunique(),'single node',nf[one].job.nunique(),'multi-node with a silent host',L[L.nodes>1].job.nunique())
slots=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(slots.index.min()*600),float(slots.index.max()*600+600); cut=t0+.6*(t1-t0); units=int(slots[(slots.index*600<cut)].median()); print('period',pd.to_datetime([t0,cut,t1],unit='s').strftime('%Y-%m-%d').tolist(),'median hosts per slot, selection',units,'test',int(slots[slots.index*600>=cut].median()))
u={h:i for i,h in enumerate(np.sort(d.unit.unique()))}; U=len(u); L['unit']=L.unit.map(u); L=L[['S','unit','a','nodes','job','e']].astype({'a':float}).sort_values('S').reset_index(drop=True); L['inc']=jc.incidents(L.S.values,30)
A=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_alerts.parquet'))]); A['rule']=A.rule.astype(str); A['unit']=A.unit.map(u); al={k:x[['t','unit','job']].astype({'t':float}) for k,x in A.groupby('rule')}; del A
# history rules: an alert every hour while a job runs on a host (of a user) with a node-failure job in the last days
fail=nf.drop_duplicates(['job','unit'])[['unit','user','e','job']]; dd=d[['unit','user','job','a','last']]
def history(key,days,cap=6*10**7):
    f=np.sort(fail[[key,'e']].drop_duplicates().values.astype('f8')[:,0]*1e11+fail[[key,'e']].drop_duplicates().values.astype('f8')[:,1]); has=dd[dd[key].isin(fail[key].unique())]; k=has[key].values.astype('f8')*1e11; i=np.searchsorted(f,k+has['last'].values,'left'); prev=np.where(i>0,f[np.maximum(i-1,0)]-k,-1e18); has=has[prev>has.a.values-days*DAY]
    n=((has['last']-has.a)//3600+1).clip(lower=0).astype(int).values
    if n.sum()>cap: return None
    r=np.repeat(np.arange(len(has)),n); q=np.arange(n.sum())-np.repeat(np.cumsum(n)-n,n); t=has.a.values[r]+q*3600.; k=has[key].values[r].astype('f8')*1e11; i=np.searchsorted(f,k+t,'left'); prev=np.where(i>0,f[np.maximum(i-1,0)]-k,-1e18); ok=(t-prev<days*DAY)
    x=pd.DataFrame(dict(t=t[ok],unit=has.unit.map(u).values[r][ok],job=has.job.values[r][ok])); return jc.thin(x,W)
for key,D in (('unit',(7,30,90)),('user',(1,7,30))):
    for x in D:
        h=history(key,x)
        if h is not None: al[f'{"host" if key=="unit" else "user"} failed in {x} d']=h
        else: print(key,x,'too many alerts, over any budget')
al={k:v[(v.t>=t0)&(v.t<t1)] for k,v in al.items()}; seen={k:v[v.t<cut] for k,v in al.items()}; later={k:v[v.t>=cut] for k,v in al.items()}; rate={k:jc.notifications(v.t.values,W)/((cut-t0)/DAY) for k,v in seen.items()}
first,last=L[L.S<cut],L[L.S>=cut]; nodes=d.drop_duplicates('job').set_index('job').nodes; J=d.drop_duplicates('job')[['a','e','nodes']]
spend=lambda v: jc.actions(v.assign(nodes=nodes.reindex(v.job).values)[['t','job','nodes']],CK,W)
print('incidents: selection',first.inc.nunique(),'test',last.inc.nunique(),'jobs',first.job.nunique(),last.job.nunique()); print(jc.ceiling(L.drop_duplicates('job'),w=W).round(3).to_string(index=False))
worth=jc.break_even(first.drop_duplicates('job'),J[J.a<cut],CK,W); print('break-even precision',round(worth['precision'],4))
ok=[k for k in seen if rate[k]<=max(B)]; print('rules',len(al),'within the largest budget',len(ok)); T=jc.score({k:seen[k] for k in ok},first,units,W,spent={k:spend(seen[k])[1] for k in ok},checkpoint=CK,typical=worth['benefit']); T['rate']=pd.Series(rate); G2=['saved','saved_low','saved_high','spent']
def outcome(k):
    v=later[k]; e=jc.evidence(v,last,units,W); s=pd.Series(jc.saved_work(v,last,W,checkpoint=CK)).groupby(last.job.values).max().sum() if len(v) else 0.; c=spend(v)[1]; return dict(later_inc=e['hits'],later_exp=e['expected'],later_p=e['p'],later_saved=s,later_spent=c,later_net=s-c)
res={k:outcome(k) for k in ok}; T=T.join(pd.DataFrame(res).T); T.to_csv(P+'k1_rules.csv'); print(T.sort_values('p').drop(columns=['saved_high']).round(4).to_string()); rows=[]
for b in B:
    fit=[k for k in ok if rate[k]<=b]
    if not fit: continue
    q=T.loc[fit,['hits','jobs','expected','p','notifications']+G2]
    for s,k in (('per rule',jc.choose(q.drop(columns=G2),family=1)[0]),('test 1',jc.choose(q.drop(columns=G2))[0]),('tests 1 and 2',jc.choose(q)[0])): rows.append(dict(budget=b,candidates=len(fit),standard=s,pick=k or 'none',**(res[k] if k else dict(later_inc=0,later_exp=0,later_p=1,later_saved=0,later_spent=0,later_net=0))))
R=pd.DataFrame(rows); R.to_csv(P+'k1_choice.csv',index=False); print(R.round(4).to_string(index=False)); v=jc.choose(T.loc[ok,['hits','jobs','expected','p','notifications']+G2])[1]; print(v.verdict.value_counts().to_dict())
rng=np.random.default_rng(0); wrong=[]; sp=T.spent.to_dict()
for _ in range(SHIFTS):
    t=jc.score(jc.shifted({k:seen[k] for k in ok},t0,cut,rng),first,units,W,spent=sp,checkpoint=CK,typical=worth['benefit'])
    for b in B:
        q=t.loc[[k for k in ok if rate[k]<=b]]
        if len(q): wrong.append((b,jc.choose(q.drop(columns=G2),family=1)[0] is not None,jc.choose(q.drop(columns=G2))[0] is not None,jc.choose(q)[0] is not None))
if wrong: N=pd.DataFrame(wrong,columns=['budget','per rule','test 1','tests 1 and 2']).groupby('budget').mean(); print('false deployments'); print(N.round(3).to_string()); N.to_csv(P+'k1_false.csv')
