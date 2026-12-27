"""Addendum T: does the failure history of a unit say where the next loss will be? Weekly ranking by the exponentially weighted number of earlier losses.
usage: x5_history_rank.py  -> OUT/netop/x5_history.csv (OUT: see settings.py)"""
import sys, json, numpy as np, pandas as pd
sys.path[:0]=[__import__('os').path.dirname(__import__('os').path.abspath(__file__))]; from settings import *; import jobclock as jc
D=TABLES; WK=7*86400.; TAUS=(7,30,90,365,np.inf); rng=np.random.default_rng(3); out=[]
def load(s):
    if s in ('mira','theta'):
        m=json.load(open(D+f'{s}_meta.json')); L=pd.read_parquet(D+f'{s}_losses.parquet'); E=pd.read_parquet(D+f'{s}_events.parquet'); return dict(jobs=L[['S','unit','a','nodes','job']],all=E.rename(columns={'t':'S'})[['S','unit']]),m['t0'],m['t1'],m['cut'],int(m['n_units'])
    if s=='m100':
        b=pd.read_parquet(D+'marconi100_blocks.parquet'); L=pd.read_parquet(D+'marconi100_losses.parquet'); E=pd.read_parquet(D+'marconi100_events.parquet').rename(columns={'t':'S'}); t0,t1=float(b.start.min()),float(b.stop.max()); n=int(max(L.unit.max(),E.unit.max())+1); N=pd.read_parquet(D+'marconi100_lost_node_jobs.parquet').drop_duplicates('event'); return dict(jobs=L[['S','unit','a','nodes','job']],lost_nodes=N[['S','unit','a','nodes','job']],all=E[['S','unit']]),t0,t1,t0+.6*(t1-t0),n
    m=json.load(open(D+'stampede_meta.json')); L=pd.read_parquet(D+'stampede_losses.parquet'); J=pd.read_parquet(D+'stampede_alerts.parquet',columns=['unit']); return dict(jobs=L[['S','unit','a','nodes','job']]),m['t0'],m['t1'],m['cut'],int(max(L.unit.max(),J.unit.max())+1)
def dedupe(d,gap=86400.): d=d.sort_values(['unit','S']); return d[~(d.groupby('unit').S.diff()<gap)]        # one failure of a unit can write many events within a day
def score_at(t,S,U,n,tau):
    k=S<t; w=np.exp(-(t-S[k])/86400/tau) if np.isfinite(tau) else np.ones(k.sum()); return np.bincount(U[k],weights=w,minlength=n)
def auc(sc,pos):       # ties count one half
    o=np.argsort(sc,kind='stable'); r=pd.Series(sc).rank().values; n1=pos.sum(); n0=len(sc)-n1; return (r[pos].sum()-n1*(n1+1)/2)/(n1*n0) if n1 and n0 else np.nan
def top(sc,share):      # probability that a unit is in the top share when ties are broken at random
    n=len(sc); k=int(round(share*n)); v=np.sort(sc)[::-1][k-1]; above,eq=(sc>v),(sc==v); return above+eq*((k-above.sum())/eq.sum())
for s in ('m100','mira','theta','stampede'):
    T,t0,t1,cut,n=load(s)
    seen=np.unique(np.concatenate([x.unit.values.astype(int) for x in T.values()])); n=max(n,len(seen)) if s!='stampede' else n; new=pd.Series(np.arange(len(seen)),index=seen)      # compact numbers: units without any loss fill the rest
    for kind,L in T.items():
        L=L.assign(unit=new.reindex(L.unit.values.astype(int)).values); raw=L; L=dedupe(L); S,U=L.S.values.astype(float),L.unit.values.astype(int); weeks=np.arange(t0+90*86400,t1,WK); res={}
        for tau in TAUS:
            rows=[]
            for t in weeks:
                now=(S>=t)&(S<min(t+WK,t1)); 
                if not now.any(): continue
                sc=score_at(t,S,U,n,tau); pos=np.zeros(n,bool); pos[U[now]]=True; p5=top(sc,.05); p1=top(sc,.01); rows.append((t,auc(sc,pos),pos.sum(),now.sum(),p5[U[now]].sum(),p1[U[now]].sum(),(sc>0).mean()))
            res[tau]=pd.DataFrame(rows,columns='t auc units losses top5 top1 known'.split())
        first={k:np.average(v.auc[(v.t<cut)&v.auc.notna()],weights=v.units[(v.t<cut)&v.auc.notna()]) for k,v in res.items()}; tau=max(first,key=first.get); v=res[tau]; v=v[v.t>=cut].reset_index(drop=True); w=lambda i:(np.nansum(v.auc.values[i]*v.units.values[i])/v.units.values[i][~np.isnan(v.auc.values[i])].sum(),v.top5.values[i].sum()/v.losses.values[i].sum(),v.top1.values[i].sum()/v.losses.values[i].sum()); b=np.array([w(rng.integers(0,len(v),len(v))) for _ in range(2000)]); a5=w(np.arange(len(v))); r=dict(system=s,losses=kind,units=n,tau_days=tau,auc_first=first[tau],losses_later=int(v.losses.sum()),auc=a5[0],auc_lo=np.quantile(b[:,0],.025),auc_hi=np.quantile(b[:,0],.975),top5=a5[1],top5_lo=np.quantile(b[:,1],.025),top5_hi=np.quantile(b[:,1],.975),top1=a5[2],known=v.known.mean())
        if 'a' in raw:     # bound: work lost by jobs all of whose failing units were in the top 5% at the last ranking before the job started
            q=raw[(raw.S>=cut)&raw.a.notna()].sort_values('S'); inn=np.array([top(score_at(max(a-((a-t0)%WK),t0),S,U,n,tau),.05)[u] for a,u in zip(q.a.values,q.unit.values.astype(int))]); g=q.assign(inn=inn).groupby('job').agg(S=('S','min'),a=('a','first'),nodes=('nodes','first'),inn=('inn','min'),k=('S','size')); lost=((g.S-g.a)/3600*g.nodes).clip(lower=0).values; r.update(jobs_later=len(g),avoidable=(lost*g.inn.values).sum()/lost.sum(),avoidable_jobs=g.inn.mean(),largest_share=(lost*g.inn.values).max()/lost.sum())
        out.append(r); print({k:(round(float(v),3) if not isinstance(v,str) else v) for k,v in r.items()},flush=True)
pd.DataFrame(out).to_csv(OUT+'netop/x5_history.csv',index=False)
