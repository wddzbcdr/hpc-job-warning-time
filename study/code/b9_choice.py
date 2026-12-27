"""Addendum B, step B3, second half: which option each evaluation standard chooses on the validation block (none allowed), and what the choice gives on the test block. usage: b9_choice.py TAG [job column]"""
import sys, json, numpy as np, pandas as pd
TAG=sys.argv[1]; J=sys.argv[2] if len(sys.argv)>2 else 'job15_90'; O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); R=[]
for (c,B,f),g in O.groupby(['cost','budget','fold']):
    cst='v_notif' if c=='merged' else 'v_alerts'; g=g.set_index('set'); n=g[g.v_node>g.v_nodeL]; j=g[(g['v_'+J]>g.v_jobL)]
    a=n.sort_values(['v_node',cst],ascending=[False,True]).index[0] if len(n) else 'none'; b=j.sort_values(['v_'+J,'v_saved',cst],ascending=[False,False,True]).index[0] if len(j) else 'none'
    t=lambda m,k:0 if m=='none' else g.loc[m,k]; best=g['t_'+J].max(); R.append(dict(cost=c,budget=B,fold=f,node=a,job=b,differ=a!=b,node_ev=t(a,'t_node'),node_slots=t(a,'t_slots'),node_jobs=t(a,'t_'+J),node_jobsE=t(a,'t_jobE'),node_notif=t(a,'t_notif'),node_alerts=t(a,'t_alerts'),job_ev=t(b,'t_node'),job_jobs=t(b,'t_'+J),job_notif=t(b,'t_notif'),best=best,best_set=g['t_'+J].idxmax() if best else 'none'))
R=pd.DataFrame(R); R.to_parquet(f'/tmp/work/b9_{TAG}_{J}.parquet'); pd.set_option('display.width',250)
print('choices per fold (node standard / job standard)'); print(R.assign(x=R.node+'/'+R.job).pivot_table(index=['cost','budget'],columns='fold',values='x',aggfunc='first').to_string())
print(R.groupby(['cost','budget']).agg(differ=('differ','sum'),node_ev=('node_ev','sum'),node_times=('node_slots','sum'),node_jobs=('node_jobs','sum'),by_chance=('node_jobsE','sum'),node_notif=('node_notif','mean'),node_alerts=('node_alerts','mean'),job_ev=('job_ev','sum'),job_jobs=('job_jobs','sum'),job_notif=('job_notif','mean'),best_hindsight=('best','sum')).round(2).to_string())
