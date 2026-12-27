"""Export the rule alerts, losses, events and the job at every alert of Mira or Theta as plain tables for the toolkit. usage: x2_export_alcf.py mira|theta"""
import sys, numpy as np, pandas as pd, contextlib, io; SYS=sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    if SYS=='mira':
        s=open('/tmp/work/code/g14_gate_mira.py').read(); exec(s[:s.index("j=j.sort_values('S')")]); names=[(r.q,r.c) for r in R.itertuples()]; lab=[f'{r.msg} c={r.c}' for r in R.itertuples()]
    else:
        s=open('/tmp/work/code/g13_gate_theta.py').read(); exec(s[:s.index("cutd=R[")]); names=[(r.key,r.c) for r in R.itertuples()]; lab=[f'{r.key} c={r.c}' for r in R.itertuples()]
R['rule']=lab; keep=[i for i in range(len(R)) if R.tr_rate[i]<=5]; out=[]
for i in keep:
    a,ab=AL[names[i]]; out.append(pd.DataFrame(dict(rule=lab[i],t=np.asarray(a,float),unit=np.asarray(ab).astype('i4'))))
A=pd.concat(out,ignore_index=True)
# the job on the hardware at the time of each alert (one lookup per distinct unit and time)
U=A[['t','unit']].drop_duplicates().reset_index(drop=True)
if SYS=='mira':
    w=which(b2m[U.unit.values],U.t.values,ps,K); g=w>=0; U['job']=-1; U['nodes']=0.; q=pd.MultiIndex.from_arrays([K[w[g],1],K[w[g],2],K[w[g],3]]); U.loc[g,'job']=pd.factorize(q)[0]; U.loc[g,'nodes']=K[w[g],3]
    L=j[['S','a','b','NODES_USED']].rename(columns={'b':'unit','NODES_USED':'nodes'}).assign(E=(j.END_TIMESTAMP-T0).dt.total_seconds()); ev=pd.DataFrame(dict(t=FE[:,0],unit=FE[:,1].astype(int))); jb=pd.DataFrame(dict(a=J.a.values,e=J.e.values,nodes=J.NODES_USED.values)); n_units=NB
else:
    js=J.a.values[JX]; ix=np.array([holder(int(n),t,js,EN,LO,HI,3*86400.) for n,t in zip(U.unit.values,U.t.values)]); g=ix>=0; U['job']=-1; U['nodes']=0.; U.loc[g,'job']=JX[ix[g]]; U.loc[g,'nodes']=J.NODES_USED.values[JX[ix[g]]].astype(float)
    L=Q[['S','a','nid','NODES_USED','e']].rename(columns={'nid':'unit','NODES_USED':'nodes','e':'E'}); ev=E.rename(columns={'S':'t','nid':'unit'})[['t','unit']]; jb=J[['a','e','NODES_USED']].rename(columns={'NODES_USED':'nodes'}); n_units=NB
A=A.merge(U,on=['t','unit'],how='left'); d=f'/tmp/work/x2_{SYS}'; A.to_parquet(d+'_alerts.parquet'); L.to_parquet(d+'_losses.parquet'); ev.to_parquet(d+'_events.parquet'); jb.to_parquet(d+'_jobs.parquet'); pd.Series(dict(t0=t0,t1=t1,cut=cut,n_units=n_units)).to_json(d+'_meta.json')
print(SYS,'rules',len(keep),'alerts',len(A),'with a job',round((A.job>=0).mean(),3),'losses',len(L),'events',len(ev),'units',n_units)
