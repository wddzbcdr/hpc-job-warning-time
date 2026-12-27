"""Mira: second gate, training period. For rules that pass the 95% limit on incidents: node-hours saved minus one C-minute checkpoint of the job on the board at every alert (one checkpoint per job and hour).
Uses the board-to-job map of m11_value.py."""
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    s=open('/tmp/work/code/m11_value.py').read(); i=s.index("for i,r in R.iterrows():"); k=s.index("def null95("); m=s.index("tej=j[j.S>=cut]"); exec(s[:i]+s[k:m])
from scipy.stats import poisson
@njit
def which(p,t,ps,K):
    o=np.full(len(p),-1,np.int64)
    for i in range(len(p)):
        lo,hi=ps[p[i]],ps[p[i]+1]; k=lo+np.searchsorted(K[lo:hi,1],t[i],'right')-1; q=0
        while k>=lo and q<200:
            if K[k,2]>t[i]: o[i]=k; break
            k-=1; q+=1
    return o
def actions(p,t):
    '''one checkpoint per job and hour: alerts on the same job within 60 min count once; returns node count summed over actions'''
    w=which(p,t,ps,K); g=w>=0; q=pd.DataFrame(dict(a=K[w[g],1],e=K[w[g],2],n=K[w[g],3],t=t[g])).sort_values(['a','e','n','t']); q['new']=(q.groupby(['a','e','n']).t.diff().fillna(1e9)>3600); q['c']=q.groupby(['a','e','n']).new.cumsum(); f=q.drop_duplicates(['a','e','n','c']); return float(f.n.sum()),len(f)
j=j.sort_values('S').reset_index(drop=True); j['inc']=(j.S.diff().fillna(1e9)>1800).cumsum(); out=[]; e=R[(R.tr_rate<=5)&(R.tr_job>0)]; K_=int((R.tr_rate<=5).sum())
for r in e.itertuples():
    a0,b0=AL[(r.q,r.c)]
    for nm,l,h in (('train',t0,cut),('test',cut,t1)):
        u=(a0>=l)&(a0<h); a,ab=a0[u],b0[u]; o=np.argsort(a); a,ab=a[o],ab[o]; W=j[(j.S>=l)&(j.S<h)]; hj=caught(a,ab,W.S.values,W.b.values,W.a.values); x=np.sort(a); lo=np.maximum(W.S.values-5400,W.a.values); hi=W.S.values-900; n=np.where(hi>lo,np.searchsorted(x,hi,'right')-np.searchsorted(x,np.minimum(lo,hi),'left'),0); lam=(1-(1-1/NB)**n).sum(); sv=0.
        for z_ in W[hj].itertuples():
            t=a[(ab==z_.b)&(a>=max(z_.S-5400,z_.a))&(a<=z_.S-900)].min(); sv+=z_.NODES_USED*(t-z_.a)/3600
        nn,na=actions(b2m[ab],a); ninc=W[hj].inc.nunique(); out.append(dict(rule=f'{r.msg} c={r.c}',period=nm,rate=round(merged(np.sort(a),3600.)/((h-l)/86400),3) if len(a) else 0,alerts=len(a),actions=na,protected=int(hj.sum()),inc=ninc,p=poisson.sf(ninc-1,lam),saved=round(sv),cost5=round(nn*5/60),net5=round(sv-nn*5/60),net1=round(sv-nn/60)))
O=pd.DataFrame(out); O.to_parquet('/tmp/work/g14_mira.parquet'); print('rules within 5 per day',K_,'family limit p <',round(.05/K_,6)); print(O.to_string(index=False))
