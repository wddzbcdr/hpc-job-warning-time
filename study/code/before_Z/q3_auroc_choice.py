"""Addendum P-C on Marconi100: choose the model by the usual slot-level AUROC or average precision of the label (does the label turn anomalous 30 to 90 min later?), deploy it at every budget, count what it does for running jobs in the next block.
Reads the full validation scores (b4_seed*.npz) and the exported alerts."""
import sys, numpy as np, pandas as pd; from scipy.stats import poisson
sys.path.insert(0,'/tmp/work/code'); from common import *
sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
D='/tmp/work/'; O=D+'anyunit/'; BUD=(.1,.25,.5,1,2,5); W=jc.Window(); say=lambda *x: print(*x,flush=True)
pos=np.zeros((N,T),bool)
for r,k in zip(*np.nonzero(EV)): pos[r,max(0,k-1-HI):max(0,k-LO)]=True
rows=pd.read_parquet(D+'x3_job_rows.parquet'); held=rows.groupby('job').unit.nunique(); key_=rows.drop_duplicates(['unit','a']).set_index(['unit','a']).job; blocks=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); U=int(round(blocks.units.mean())); NODES=rows.unit.nunique()
jl=pd.read_parquet(D+'x1_job_losses.parquet'); jl['job']=key_.reindex(pd.MultiIndex.from_frame(jl[['unit','a']])).values; jl=jl[jl.a.notna()].copy(); miss=jl.job.isna(); jl.loc[miss,'job']=-2-np.arange(miss.sum()); jl['job']=jl.job.astype(int); jl['units']=held.reindex(jl.job).fillna(1).values*U/NODES; jl['inc']=jc.incidents(jl.S.values)
M=[]; out=[]
def auc_ap(s,y):
    o=np.argsort(-s,kind='stable'); s,y=s[o],y[o]; last=np.r_[np.flatnonzero(np.diff(s)!=0),len(s)-1]; tp=np.cumsum(y)[last].astype(float); fp=(last+1)-tp; P_,N_=tp[-1],fp[-1]; tpr,fpr=np.r_[0,tp/P_],np.r_[0,fp/N_]; pr=tp/(tp+fp); return float(((tpr[1:]+tpr[:-1])/2*np.diff(fpr)).sum()),float((np.diff(np.r_[0,tp/P_])*pr).sum())
for seed in (0,1,2):
    q=np.load(f'{D}b4_seed{seed}.npz'); key,Q=q['key'],q['P']; r_,t_=key//T,key%T; b_=block[t_]; y=pos[r_,t_]; sc=scor[r_,t_]; A=pd.read_parquet(f'{D}x1_alerts_seed{seed}.parquet'); at=pd.read_parquet(f'{D}x3_jobs_seed{seed}.parquet')
    for f in range(153,159):
        ix=np.flatnonzero((b_==f-1)&sc&np.isfinite(Q[:,3])); row_=dict(seed=seed,fold=f,slots=len(ix),positives=int(y[ix].sum()))
        for i,m in enumerate('ABC'): row_['auc_'+m],row_['ap_'+m]=auc_ap(Q[ix,3+i],y[ix])
        M.append(row_)
        for std in ('auc','ap'):
            m=max('ABC',key=lambda c:row_[f'{std}_{c}']); d=jl[(jl.block==f)&(jl.m>0)] if 'block' in jl else None
            for b in BUD:
                g=A[(A['set']==m)&(A.budget==b)&(A.fold==f)&(A.part=='t')]; aj=at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]; d=jl[(jl.S>=blocks.start[f])&(jl.S<blocks.stop[f])] if d is None else d
                for scope,x in (('failing node',None),('any node of the job',aj)): e=jc.evidence(g,d,U,W,x) if len(g) else dict(hits=0,expected=0.); out.append(dict(seed=seed,fold=f,budget=b,standard=std,pick=m,scope=scope,alerts=len(g),hits=e['hits'],expected=e['expected']))
    say('seed',seed,'done')
M=pd.DataFrame(M); say(M.round(4).to_string(index=False)); M.to_csv(O+'q3_m100_auc.csv',index=False); R=pd.DataFrame(out); R.to_csv(O+'q3_m100_choice.csv',index=False)
say(R[R.scope=='failing node'].drop_duplicates(['seed','fold','standard']).pivot_table(index=['standard','seed'],columns='fold',values='pick',aggfunc='first').to_string()); g=R.groupby(['standard','scope','seed'])[['alerts','hits','expected']].sum(); g['p']=[poisson.sf(h-1,e) if h else 1. for h,e in zip(g.hits,g.expected)]; say(g.round(3).to_string())
