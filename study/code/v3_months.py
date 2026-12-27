"""How many months of records does it take to prove that a warning is worth deploying? Simulation from the real incidents: a predictor with recall r and precision q (right notifications / all) warns 30 min ahead; values per incident are drawn from the observed node-hours saved; every notification costs one average checkpoint per warned job (phi = 0.3).
Gate 1: Poisson test against random units at 0.05 / candidates. Gate 2: gamma lower limit of the savings above the cost. Result: months for 80% power."""
import sys, numpy as np, pandas as pd; sys.path.insert(0,'/tmp/work/toolkit'); import jobclock as jc; from scipy.stats import poisson, chi2
rng=np.random.default_rng(0); LEAD=30; D={}
def values(L,ck):
    L=L.sort_values('S').drop_duplicates('job') if 'job' in L else L.drop_duplicates(['a','E','nodes']); L=L.assign(inc=jc.incidents(L.S.values)); run=((L.S-L.a)/60-LEAD).clip(lower=0); v=L.nodes*np.where(ck(L.nodes.values)<=LEAD,run,0)/60; return v.groupby(L.inc).sum().values, L.groupby('inc').size().mean()
ck=dict(m=jc.checkpoint_minutes(320,2,np.inf),i=jc.checkpoint_minutes(16,4,240,nodes_per_link=128),t=jc.checkpoint_minutes(208,1,172))
J=pd.read_parquet('/tmp/work/x1_job_losses.parquet'); B=pd.read_parquet('/tmp/work/x1_blocks.parquet'); s=J[(J.S>=B.start.iloc[1])&(J.m>0)]; mo=(B.stop.iloc[-1]-B.start.iloc[1])/86400/30.4; D['Marconi100']=(*values(s,ck['m']),s.inc.nunique()/mo,740,pd.read_parquet('/tmp/work/x3_jobs_all.parquet'),ck['m'])
for n,k in (('mira','i'),('theta','t')):
    L=pd.read_parquet(f'/tmp/work/x2_{n}_losses.parquet'); v,z=values(L,ck[k]); D[n.capitalize()]=(v,z,len(v)/((L.S.max()-L.S.min())/86400/30.4),{'mira':1536,'theta':4392}[n],pd.read_parquet(f'/tmp/work/x2_{n}_jobs.parquet'),ck[k])
rows=[]
for nm,(v,jobs_per_inc,rate,units,jobs,c) in D.items():
    w=(jobs.nodes*(jobs.e-jobs.a)).clip(lower=0); cost=float((c(jobs.nodes.values)/60*jobs.nodes*w).sum()/w.sum()); print(nm,'incidents/month',round(rate,2),'jobs per incident',round(jobs_per_inc,2),'median/mean node-hours saved per incident',round(np.median(v)),round(v.mean()),'cost per action',round(cost,2))
    for r in (.05,.1,.2,.4):
        for q in (.5,.1,.05,.02):
            got={1:None,2:None}
            for m in (1,2,3,4,6,8,10,12,15,18,24,30,36,48,60,84,120):
                h=rng.poisson(rate*m*r,400); f=h/q; lam=f/(m*30.4*24)*1.25/units*rate*m; need=np.array([poisson.isf(.05/3,x)+1 if x>0 else 1 for x in lam]); g1=h>=need
                low=np.array([jc.gamma_lower(rng.choice(v,k)) if k else 0. for k in h]); spent=(h*jobs_per_inc+(f-h))*cost; g2=g1&(low>spent)
                for i,g in ((1,g1),(2,g2)):
                    if got[i] is None and g.mean()>=.8: got[i]=m
            rows.append(dict(system=nm,recall=r,precision=q,gate1=got[1],both=got[2]))
O=pd.DataFrame(rows); O.to_parquet('/tmp/work/v3_months.parquet'); print(O.pivot_table(index=['system','recall'],columns='precision',values='both',aggfunc='first',dropna=False).to_string()); print('gate 1 only'); print(O.pivot_table(index=['system','recall'],columns='precision',values='gate1',aggfunc='first',dropna=False).to_string())
