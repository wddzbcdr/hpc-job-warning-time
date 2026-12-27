"""Export the alerts of the released models (thresholds from the validation block at each budget) as plain tables for the toolkit. usage: x1_export_m100.py SCORES.npz TAG"""
import sys; src=open('/tmp/work/code/g5_control.py').read(); sys.argv=[sys.argv[0],sys.argv[1],sys.argv[2],'1']; exec(src[:src.index('def real():')])
O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); O=O[(O.cost=='merged')&(O.budget<=5)]; out=[]
for r in O.itertuples():
    i='ABC'.index(r.set)
    for p,b in (('v',r.fold-1),('t',r.fold)):
        ix=np.flatnonzero(B_==b); s=Q[ix,i+3*(p=='v')]; k=key[ix[s>r.th]]; k=k[thin(k//T,k%T)] if len(k) else k; out.append(pd.DataFrame(dict(fold=r.fold,budget=r.budget,set=r.set,part=p,block=b,unit=k//T,t=close(k%T))))
D=pd.concat(out); D.to_parquet(f'/tmp/work/x1_alerts_{TAG}.parquet'); print(TAG,len(D),'alerts'); 
if TAG=='seed0':
    sl=pd.DataFrame(dict(b=B_,t=T_)).groupby(['b','t']).size(); print('scorable nodes per slot',sl.groupby('b').mean().round(0).to_dict()); pd.DataFrame([dict(block=b,start=close(T_[B_==b].min()),stop=close(T_[B_==b].max()),days=DAYS[b],units=sl[b].mean()) for b in BL]).to_parquet('/tmp/work/x1_blocks.parquet')
    L_=l.copy(); st=[]
    for x in L_.itertuples():
        a,e=JN[x.node] if x.node in JN else (np.array([]),np.array([])); k=np.searchsorted(a,x.last,'right'); g=np.flatnonzero(e[max(0,k-300):k]>x.last-120); st.append(a[max(0,k-300)+g[-1]] if len(g) else np.nan)
    L_['a']=st; L_['unit']=row[L_.node.astype(int)]; L_.rename(columns={'last':'S'})[['S','unit','a','inc','isolated','nf']].to_parquet('/tmp/work/x1_busy_losses.parquet'); print('busy losses',len(L_),'with a job start',L_.a.notna().sum())
    F_=FN[(FN.node<1000)].copy(); F_=F_[row[F_.node.astype(int)]>=0]; F_['unit']=row[F_.node.astype(int)]; F_['S']=[b_.S[i] if b_.S[i]==b_.S[i] else b_.e[i] for i in F_.i]; F_['a']=[b_.a[i] for i in F_.i]; F_['E']=[b_.e[i] for i in F_.i]; F_['nodes']=[max(1,b_.nraw[i]) for i in F_.i]; F_['inc']=[int(b_.inc[i]) for i in F_.i]; F_['job']=F_.i; F_[['job','S','unit','a','E','nodes','inc']].to_parquet('/tmp/work/x1_job_losses.parquet'); print('job losses',len(F_),F_.inc.nunique())
    pd.DataFrame(dict(unit=[r for r,_ in EVL],t=[(k+t0)*900. for _,k in EVL])).to_parquet('/tmp/work/x1_events.parquet'); print('label events',len(EVL))
