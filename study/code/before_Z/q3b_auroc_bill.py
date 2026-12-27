"""What do the models chosen by label AUROC or average precision do to the bill of the next block? (on top of the best interval before the block; choice and result count the same losses)"""
import sys, numpy as np, pandas as pd; sys.path[:0]=['/mnt/project-files/paper2/code']; from settings import *; import jobclock as jc
T='/tmp/work/tables/marconi100_'; W=jc.Window(); CK=cost('m100'); HB={f:60.*hours('m100',block=f) for f in range(153,159)}; C=pd.read_csv('/tmp/work/anyunit/q3_m100_choice.csv'); C=C[C.scope=='any node of the job']; busy=pd.read_parquet(T+'busy_losses.parquet'); jobl=pd.read_parquet(T+'job_losses.parquet'); blocks=pd.read_parquet(T+'blocks.parquet').set_index('block'); N=int(round(blocks.units.mean())); out=[]
for d in (busy,jobl): d['inc']=jc.incidents(d.S.values)
for s in (0,1,2):
    A=pd.read_parquet(f'{T}alerts_seed{s}.parquet'); at=pd.read_parquet(f'{T}alert_jobs_seed{s}.parquet')
    for r in C[C.seed==s].itertuples():
        g=A[(A['set']==r.pick)&(A.budget==r.budget)&(A.fold==r.fold)&(A.part=='t')]; aj=at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]; e=jc.evidence(g,busy[(busy.block==r.fold)&(busy.m>0)],N,W,aj) if len(g) else dict(hits=0,expected=0.); _,spent,v=jc.bill(aj,busy[(busy.block==r.fold)&(busy.m>0)],CK,HB[r.fold],W); out.append(dict(standard=r.standard,seed=s,fold=r.fold,budget=r.budget,pick=r.pick,hits=e['hits'],expected=e['expected'],saved=v.sum(),spent=spent))
O=pd.DataFrame(out); O.to_csv('/tmp/work/new/anyunit/q3b_m100_bill.csv',index=False); print(O.groupby(['standard','seed'])[['hits','expected','saved','spent']].sum().round(2).to_string()); print(O.groupby('standard')[['hits','expected','saved','spent']].sum().round(1).to_string())
