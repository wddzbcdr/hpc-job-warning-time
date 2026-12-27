"""Addendum Q1: does any real candidate pass both tests in the selection period when test 2 is the full bill on top of the best single interval?
Test 1: a warning on any unit of the job, 15 to 90 min before the loss, 0.05/K. Test 2: lower limit of the work saved beyond the schedule > node-hours of all extra checkpoints. Also without any schedule (for comparison).
usage: q1_bill_select.py mira|theta|stampede|m100"""
import sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/tk'); import jobclock as jc
SYS=sys.argv[1]; D='/tmp/work/'; O=D+'anyunit/'; W=jc.Window(); B=(.1,.25,.5,1,2,5); DAY=86400.; say=lambda *x: print(*x,flush=True); H=dict(m100=8,stampede=3,mira=8,theta=12)[SYS]*60.
CK=dict(mira=jc.checkpoint_minutes(16,4,240,share=.3,nodes_per_link=128),theta=jc.checkpoint_minutes(208,1,172,share=.3),stampede=jc.checkpoint_minutes(32,1,150,share=.3),m100=jc.checkpoint_minutes(320,2,np.inf,share=.3))[SYS]
def tables(cand,aj,losses,N,groups,tag,all_lost=None,times=None):
    """score with the bill; all_lost: a wider table of lost jobs for the bill (Stampede)"""
    t=jc.score({k:(times or cand)[k] for k in cand},losses,N,W,checkpoint=CK,alert_jobs=aj,interval=H)
    if all_lost is not None:
        for k in cand: _,c,v=jc.bill(aj[k],all_lost,CK,H,W); t.loc[k,['saved','saved_low','spent']]=[v.sum(),jc.gamma_lower(v.values),c]
    f={k:jc.bill(aj[k],losses if all_lost is None else all_lost,CK,np.inf,W) for k in cand}; t['free_saved']=[f[k][2].sum() for k in t.index]; t['free_low']=[jc.gamma_lower(f[k][2].values) for k in t.index]; t['net']=t.saved-t.spent; rows=[]
    for g,ks in groups.items():
        q=t.loc[ks]; a=jc.choose(q[['hits','jobs','expected','p','notifications']])[0]; b=jc.choose(q[['hits','jobs','expected','p','notifications','saved','saved_low','saved_high','spent']])[0]; only2=q[q.saved_low>q.spent]; rows.append(dict(system=SYS,run=tag,group=str(g),candidates=len(ks),test1=a or 'none',both=b or 'none',pass2=len(only2),net_positive=int((q.net>0).sum()),free_pass2=int((q.free_low>q.spent).sum())))
    R=pd.DataFrame(rows); t.to_csv(f'{O}q1_{SYS}_{tag}.csv'); return t,R
if SYS in ('mira','theta'):
    P=f'{D}learn/{SYS}_'; meta=json.load(open(f'{D}x2_{SYS}_meta.json')); t0,t1,cut,N=meta['t0'],meta['t1'],meta['cut'],int(meta['n_units']); c30=t0+.3*(t1-t0); L=pd.read_parquet(f'{O}{SYS}_losses.parquet').sort_values('S',ignore_index=True); L['inc']=jc.incidents(L.S.values); A=pd.read_parquet(f'{O}{SYS}_alerts.parquet'); al={k:g[(g.t>=t0)&(g.t<cut)] for k,g in A.groupby('rule')}; rate={k:jc.notifications(g.t.values,W)/((cut-t0)/DAY) for k,g in al.items()}; al={k:g for k,g in al.items() if rate[k]<=5}
    aj={k:g[g.job>=0][['t','job','nodes']] for k,g in al.items()}; t,R=tables(al,aj,L[(L.S>=t0)&(L.S<cut)],N,{b:[k for k in al if rate[k]<=b] for b in B},'rules'); say(R.to_string(index=False)); say(t.sort_values('net',ascending=False).drop(columns=['jobs','saved_high']).head(12).round(3).to_string())
    z=np.load(P+'scores.npz'); m=np.load(P+'in.npz'); base,jn=float(m['base']),m['jn']; D1=(cut-c30)/DAY; per=4 if SYS=='theta' else 1
    def threshold(x,b,d):
        h,s=x[:,0],x[:,2]; mx=pd.Series(s).groupby(h).max(); u=np.sort(mx.unique()); lo,hi=0,len(u); T=mx.index.values*3600.
        while lo<hi:
            c=(lo+hi)//2
            if jc.notifications(T[mx.values>=u[c]],W)<=b*d: hi=c
            else: lo=c+1
        return u[lo] if lo<len(u) else np.inf
    c2={k:g[g.t>=c30] for k,g in al.items()}; j2={k:g[g.t>=c30] for k,g in aj.items()}; G={}
    for seed in (0,1,2):
        for nm in ('job','hw','both'):
            cv=z[f'top|{nm}|{seed}|cv|0']
            for b in B: x=cv[cv[:,2]>=threshold(cv,b,D1)]; k=f'model {nm}|{seed}|{b}'; q=jc.thin(pd.DataFrame(dict(t=base+x[:,0]*3600,unit=x[:,1].astype(int),job=x[:,3].astype(int))),W); c2[k]=q; j2[k]=q.assign(nodes=jn[q.job.values])[['t','job','nodes']]
        for b in B: G[(seed,b)]=[f'model {nm}|{seed}|{b}' for nm in ('job','hw','both')]+[k for k in al if rate[k]<=b]
    t,R2=tables(c2,j2,L[(L.S>=c30)&(L.S<cut)],N,G,'models'); say(R2.to_string(index=False)); say(t[t.index.str.startswith('model')].sort_values('net',ascending=False).drop(columns=['jobs','saved_high']).head(12).round(3).to_string()); R=pd.concat([R,R2])
elif SYS=='stampede':
    P=D+'fresco/'; d=pd.read_parquet(P+'S_all.parquet',columns=['jid','host','a','e','nh','st','last']); held=d.drop_duplicates(['jid','host']).groupby('jid').size(); d['last']=d.groupby('jid')['last'].transform('max'); J=d.drop_duplicates('jid').set_index('jid'); del d; J['nodes']=J.nh.fillna(1).clip(lower=1); sl=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(P+'S_*_slots.parquet'))]).groupby('slot').hosts.sum(); t0,t1=float(sl.index.min()*600),float(sl.index.max()*600+600); c30,cut=t0+.3*(t1-t0),t0+.6*(t1-t0); N=int(sl[(sl.index*600>=c30)&(sl.index*600<cut)].median())
    K=pd.read_parquet(P+'k_losses.parquet'); K['units']=held.reindex(K.job).values; first=K[(K.S>=c30)&(K.S<cut)]; q=J[J.st.astype(str)=='NODE_FAIL']; s=K.sort_values('S').drop_duplicates('job').set_index('job').S.reindex(q.index).values; AL=pd.DataFrame(dict(job=q.index,a=q.a.values.astype(float),nodes=q.nodes.values,S=np.where(np.isnan(s),q['last'].values.astype(float),s))); AL=AL[(AL.S>AL.a)&(AL.S>=c30)&(AL.S<cut)].copy(); AL['inc']=jc.incidents(AL.S.values); cand=pd.read_pickle(P+'m2_alerts.pkl')['cand']; aj={k:g[['t','job']].assign(nodes=J.nodes.reindex(g.job.values).values) for k,g in cand.items()}
    t,R=tables(cand,aj,first,N,{(s,b):[f'{s}|{b}|{m}' for m in ('usage','job','both')] for s in (0,1,2) for b in B},'models',all_lost=AL); say('lost jobs',len(AL),'incidents',AL.inc.nunique()); say(R.to_string(index=False)); say(t.sort_values('net',ascending=False).drop(columns=['jobs','saved_high']).head(12).round(3).to_string())
else:
    rows=pd.read_parquet(D+'x3_job_rows.parquet'); held=rows.groupby('job').unit.nunique(); NODES=rows.unit.nunique(); blocks=pd.read_parquet(D+'x1_blocks.parquet').set_index('block'); N=int(round(blocks.units.mean())); bl=pd.read_parquet(D+'x1_busy_losses.parquet'); bl=bl[bl.a.notna()&(bl.m>0)].copy(); miss=bl.job<0; bl.loc[miss,'job']=-2-np.arange(miss.sum()); bl['job']=bl.job.astype(int); bl['units']=held.reindex(bl.job).fillna(1).values*N/NODES; bl['inc']=jc.incidents(bl.S.values); RR=[]
    for s in (0,1,2):
        A=pd.read_parquet(f'{D}x1_alerts_seed{s}.parquet'); at=pd.read_parquet(f'{D}x3_jobs_seed{s}.parquet')
        for f in range(153,159):
            c={}; aj={}
            for b in B:
                for m in 'ABC':
                    x=A[(A.budget==b)&(A['set']==m)]; h=[x[(x.fold==153)&(x.part=='v')]] if f>153 else []; g=pd.concat(h+[x[(x.fold==q)&(x.part=='t')] for q in range(153,f-1)]+[x[(x.fold==f)&(x.part=='v')]]); k=f'{b}|{m}'; c[k]=g; aj[k]=at.merge(g[['unit','t']].drop_duplicates(),on=['unit','t'])[['t','job','nodes']]
            t,R=tables(c,aj,bl[bl.block.isin(range(152,f))],N,{(s,f,b):[f'{b}|{m}' for m in 'ABC'] for b in B},f'seed{s}_{f}'); RR.append(R)
            if f==158: say(t.sort_values('net',ascending=False).drop(columns=['jobs','saved_high']).head(6).round(3).to_string())
    R=pd.concat(RR)
R.to_csv(f'{O}q1_{SYS}_choice.csv',index=False); say(SYS,'choices',len(R),'| test 1 deploys',int((R.test1!='none').sum()),'| both tests deploy',int((R.both!='none').sum()),'| choices with a candidate whose lower limit exceeds the cost',int((R.pass2>0).sum()),'| the same if jobs write no checkpoints',int((R.free_pass2>0).sum()))
