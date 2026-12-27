"""Addendum G: which candidate does each standard pick? Candidates: models A, B, C plus one useful synthetic predictor U, alone or together with a useless one (I: failures of empty nodes; D: fires after the loss).
Choice = most hits on the validation evidence, if above the 95% limit of random alerts; ties go to fewer notifications; otherwise none.
usage: g6_power.py TAG"""
import sys, numpy as np, pandas as pd
TAG=sys.argv[1]; R=pd.read_parquet(f'/tmp/work/g5_{TAG}_real.parquet'); Z=pd.read_parquet(f'/tmp/work/g5_{TAG}_syn.parquet'); K=['fold','budget','evidence','std']; pd.set_option('display.width',230); pd.set_option('display.max_columns',60)
R['ok']=R.hits>R.limit; r=R[R.ok].sort_values(['hits','notif'],ascending=[False,True]).groupby(K).first()[['cand','hits','notif']].rename(columns={'cand':'rc','hits':'rh','notif':'rn'}); base=R.groupby(K).size().to_frame('x').join(r)[['rc','rh','rn']]
print('choice among the three real models, deployments per standard (of 6 folds x 4 budgets)'); print(base.assign(dep=base.rc.notna()).groupby(['evidence','std']).dep.sum().unstack().to_string())
U=Z[Z.kind=='U'].merge(base.reset_index(),on=K,how='left'); U['ok']=U.hits>U.limit; U['win']=U.ok&(U.rh.isna()|(U.hits>U.rh)|((U.hits==U.rh)&(U.notif<U.rn))); U['none']=~U.ok&U.rh.isna(); U['real']=~U.win&U.rh.notna()
s=['L_event','L_time','S_busy_inc','J_job','J_inc']
print('\nG1: share of runs in which the useful predictor is picked (d=30, p=0.5, budget 1/day), by fold'); q=U[(U.d==30)&(U.p==.5)&(U.budget==1)]; print(q.groupby(['evidence','std','r','fold']).win.mean().unstack().round(2).to_string())
print('\nG1 averaged over folds and budgets, p=0.5'); print(U[U.p==.5].groupby(['evidence','std','d','r']).win.mean().unstack([2,3]).round(2).to_string()); print('\np=0.1'); print(U[U.p==.1].groupby(['evidence','std','d','r']).win.mean().unstack([2,3]).round(2).to_string())
print('\nrule of addendum G: folds in which J_job has 80% power for U(0.4,30,0.5)'); print(U[(U.d==30)&(U.p==.5)&(U.r==.4)&(U['std']=='J_job')].groupby(['evidence','budget','fold']).win.mean().unstack().round(2).to_string())
for x in 'ID':
    V=Z[Z.kind==x][['r','p','rep']+K+['hits','limit','notif']].rename(columns={'hits':'ih','limit':'il','notif':'in_'}); q=U[(U.d==30)].merge(V,on=['r','p','rep']+K); q['iok']=q.ih>q.il; b_h=np.where(q.ok,q.hits,-1); b_i=np.where(q.iok,q.ih,-1); b_r=q.rh.fillna(-1).values; m=np.maximum(np.maximum(b_h,b_i),b_r); pick=np.where(m<0,'none',np.where((b_h==m)&(b_i<m)&(b_r<m),'useful',np.where((b_i==m)&(b_h<m)&(b_r<m),'useless',np.where((b_r==m)&(b_h<m)&(b_i<m),'real model','tie')))); q['pick']=pick
    print(f'\nG2 with {x}: what is picked, all folds and budgets, p=0.5'); print(q[q.p==.5].groupby(['evidence','std','r']).pick.value_counts(normalize=True).unstack().fillna(0).round(2).to_string())
t=U[U.p==.5]; b_=t.assign(gain=np.where(t.win,t.test_inc,0)).groupby(['evidence','std','r'])[['gain','test_inc']].mean(); print('\nincidents protected in the test block by the choice (gain) and by always taking U (test_inc), mean per fold'); print(b_.unstack().round(2).to_string())
