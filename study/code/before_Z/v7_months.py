"""How many months of records does it take to show that a warning is worth deploying, with the final tests? Simulation from the real incidents.
A predictor with recall r and precision q warns 30 minutes ahead on a unit of the job. Every caught incident brings the work its jobs would have lost beyond the last scheduled checkpoint (best single interval) and costs one checkpoint of these jobs; every false notification costs one average checkpoint.
Test 1: Poisson against random units, any unit of the job counts, 0.05/3. Test 2: gamma lower limit of the savings above the cost. Result: months for 80% power. usage: v7_months.py [hours: 0 = jobs write no checkpoints]"""
import sys, json, numpy as np, pandas as pd; sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc; from scipy.stats import poisson
NO=len(sys.argv)>1 and sys.argv[1]=='0'; T='/tmp/work/tables/'; LEAD=30.; rng=np.random.default_rng(0); D={}
CK={s:cost(s) for s in ('marconi100','stampede','mira','theta')}; H={s:hours(s) for s in CK}; M=(1,2,3,4,6,8,10,12,15,18,24,30,36,48,60,84,120)
for s,ck in CK.items():
    J=pd.read_parquet(T+s+'_jobs.parquet'); J=J[(J.e>J.a)&(J.nodes>0)]; L=pd.read_parquet(T+dict(marconi100='marconi100_busy_losses',stampede='stampede_losses').get(s,s+'_losses')+'.parquet')
    if s=='marconi100': b=pd.read_parquet(T+'marconi100_blocks.parquet'); L=L[(L.m>0)&(L.S>=b.start.iloc[0])]; months=(b.stop.iloc[-1]-b.start.iloc[0])/86400/30.4; N=int(round(b.units.mean()))
    else: meta=json.load(open(T+s+'_meta.json')); N=int(meta['n_units']); months=(meta['t1']-meta['t0'])/86400/30.4
    L=L[L.S>L.a].sort_values('S').drop_duplicates('job'); L['inc']=jc.incidents(L.S.values); n=L.nodes.values.astype(float); r=(L.S-L.a).values/60; c=np.asarray(ck(n),float); h=1e12 if NO else H[s]*60.; kept=np.floor(np.maximum(r-c,0)/h)*h; ok=(r>LEAD)&(c<=LEAD); v=pd.Series(n*np.where(ok,np.maximum(r-LEAD-kept,0),0)/60).groupby(L.inc.values).sum().values; pay=pd.Series(np.where(r>LEAD,n*c/60,0)).groupby(L.inc.values).sum().values; share=pd.Series(np.log1p(-np.minimum(L.units.values/N,.999))).groupby(L.inc.values).sum().values
    m=J.nodes.values.astype(float); w=m*(J.e-J.a).values; false=(np.asarray(ck(m),float)/60*m*w).sum()/w.sum(); rate=len(v)/months; late=pd.Series(r>LEAD).groupby(L.inc.values).any().values; D[s]=(v,pay,share,late,rate,false); print(s,'incidents per month',round(rate,2),'mean and median node-hours saved per caught incident',round(v.mean()),round(np.median(v)),'its checkpoints',round(pay.mean()),'a false one',round(false,2),'share of units held (median)',round(float(np.median(1-np.exp(share))),4),flush=True)
rows=[]
for s,(v,pay,share,late,rate,false) in D.items():
    for r in (.05,.1,.2,.4):
        for q in (.5,.1,.05,.02):
            got=[None,None,None]
            for m in M:
                g=np.zeros((400,3),bool)
                for i in range(400):
                    k=rng.integers(0,len(v),rng.poisson(rate*m)); hit=(rng.random(len(k))<r)&late[k]; h=hit.sum()
                    if not h: continue
                    f=h/q; per=f/(m*30.4*24)*1.25; lam=(1-np.exp(share[k]*per)).sum(); g[i,0]=poisson.sf(h-1,lam)<.05/3; g[i,1]=jc.gamma_lower(v[k[hit]])>pay[k[hit]].sum()+(f-h)*false; g[i,2]=g[i,0]&g[i,1]
                for j in range(3):
                    if got[j] is None and g[:,j].mean()>=.8: got[j]=m
                if all(x is not None for x in got): break
            rows.append(dict(system=s,recall=r,precision=q,test1=got[0],test2=got[1],both=got[2]))
O=pd.DataFrame(rows); O.to_csv(f"/tmp/work/new/value/v7_months{'_none' if NO else ''}.csv",index=False)
for c in ('both','test1'): print(c); print(O.pivot_table(index=['system','recall'],columns='precision',values=c,aggfunc='first',dropna=False,sort=False).to_string())
