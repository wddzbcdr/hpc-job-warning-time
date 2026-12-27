"""Mira: the choice of addendum C again, now with the option 'none' (hits must exceed the 95% limit of the same alerts on random boards) and counting incidents. Same rules, same split."""
import numpy as np, pandas as pd
from scipy.stats import poisson
s=open('/tmp/work/code/m9_select.py').read(); exec(s[:s.index("R=pd.DataFrame(R); R.to_parquet")]); R=pd.DataFrame(R); j=j.sort_values('S').reset_index(drop=True); j['inc']=(j.S.diff().fillna(1e9)>1800).cumsum()
def lim(a,b_,rt,start):
    x=np.sort(a); lo=np.maximum(rt-5400,start); hi=rt-900; n=np.where(hi>lo,np.searchsorted(x,hi,'right')-np.searchsorted(x,np.minimum(lo,hi),'left'),0); return int(poisson.ppf(.95,(1-(1-1/NB)**n).sum()))
w=j.S<cut; J1,J2=j[w],j[~w]; f=FE[FE[:,0]<cut]; L=[]
for r in R.itertuples():
    a,ab=AL[(r.q,r.c)]; u=a<cut; hj=caught(a[u],ab[u],J1.S.values,J1.b.values,J1.a.values); L.append((lim(a[u],ab[u],J1.S.values,J1.a.values),J1.inc.values[hj].size and len(set(J1.inc.values[hj])),lim(a[u],ab[u],f[:,0],np.full(len(f),-1e18))))
R['jobL'],R['inc'],R['nodeL']=zip(*L); print('rules',len(R),'with job hits above chance',int((R.tr_job>R.jobL).sum()),'with incident hits above chance',int((R.inc>R.jobL).sum()),'with node hits above chance',int((R.tr_node>R.nodeL).sum())); out=[]
for B in (.1,.25,.5,1,2,5):
    e=R[R.tr_rate<=B]
    for std,h,l in (('node events','tr_node','nodeL'),('jobs','tr_job','jobL'),('incidents','inc','jobL')):
        z=e[e[h]>e[l]].sort_values([h,'tr_rate'],ascending=[False,True]); out.append(dict(budget=B,std=std,rule='none') if not len(z) else dict(budget=B,std=std,rule=z.iloc[0].msg,c=z.iloc[0].c,train_hits=z.iloc[0][h],limit=z.iloc[0][l],test_rate=round(z.iloc[0].te_rate,2),test_node=z.iloc[0].te_node,test_job=z.iloc[0].te_job))
print(pd.DataFrame(out).to_string(index=False)); print(R.sort_values('tr_job',ascending=False).head(8)[['msg','c','tr_rate','tr_node','nodeL','tr_job','jobL','inc','te_rate','te_job']].round(2).to_string(index=False)); R.drop(columns='q').to_parquet('/tmp/work/m12_rules.parquet')
