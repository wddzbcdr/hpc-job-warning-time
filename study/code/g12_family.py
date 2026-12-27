"""Many candidate rules: how often does the job standard deploy something when the alerts carry no information? Real alerts of all rules are shifted together by a random time (circular, training period), 300 times.
Limits: 95% per rule, or 95% over all rules that fit the budget (Bonferroni). Also the real choice under both limits.
usage: g12_family.py mira|theta"""
import sys, numpy as np, pandas as pd, contextlib, io; from scipy.stats import poisson
SYS=sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    if SYS=='mira':
        s=open('/tmp/work/code/m9_select.py').read(); exec(s[:s.index("R=pd.DataFrame(R); R.to_parquet")]); R=pd.DataFrame(R); j=j.sort_values('S').reset_index(drop=True); j['inc']=(j.S.diff().fillna(1e9)>1800).cumsum(); W=j[j.S<cut]; names=[(r.q,r.c) for r in R.itertuples()]; lab=[f'{r.msg} c={r.c}' for r in R.itertuples()]; KM=1e10
    else:
        s=open('/tmp/work/code/t6_select.py').read(); exec(s[:s.index("R=pd.DataFrame(R); R.to_parquet")]); R=pd.DataFrame(R); W=Q[Q.S<cut].rename(columns={'nid':'b'}).copy(); names=[(r.key,r.c) for r in R.itertuples()]; lab=[f'{r.key} c={r.c}' for r in R.itertuples()]; KM=1e11
R['lab']=lab; rng=np.random.default_rng(1); D=cut-t0; rt,rb,ra,inc=W.S.values.astype(float),W.b.values.astype('i8'),W.a.values.astype(float),W.inc.values; lo=np.maximum(rt-5400,ra); hi=rt-900; ok=hi>lo; lo,hi,rb,inc=lo[ok],hi[ok],rb[ok],inc[ok]; ni=len(set(inc))
EL=[i for i in range(len(R)) if R.tr_rate[i]<=5]; AA=[]
for i in EL:
    a,ab=AL[names[i]]; u=a<cut; AA.append((a[u].astype(float),np.asarray(ab)[u].astype('i8')))
def one(a,ab):
    s=np.sort(a); n=np.searchsorted(s,hi,'right')-np.searchsorted(s,lo,'left'); lam=(1-(1-1/NB)**n).sum()
    if not n.any(): return 0,0.
    q=np.flatnonzero(n); k=np.sort(ab*KM+a); r=np.searchsorted(k,rb[q]*KM+hi[q],'right')>np.searchsorted(k,rb[q]*KM+lo[q],'left'); return len(set(inc[q][r])),lam
BU=(.1,.25,.5,1,2,5); rate=R.tr_rate.values[EL]; K={B:int((rate<=B).sum()) for B in BU}
def decide(H,L):
    o={}
    for B in BU:
        m=rate<=B; o[B]=((H[m]>poisson.ppf(.95,L[m])).any(),(H[m]>poisson.ppf(1-.05/K[B],L[m])).any())
    return o
x=np.array([one(*z) for z in AA]); H,L=x[:,0],x[:,1]; real=decide(H,L); N0=[]
for _ in range(300):
    d=rng.uniform(86400*3,D-86400*3); y=np.array([one(t0+(a-t0+d)%D,ab) for a,ab in AA]); N0.append(decide(y[:,0],y[:,1]))
print(SYS,'incidents in the training period',ni,'rules up to 5 per day',len(EL)); print(pd.DataFrame([dict(budget=B,rules=K[B],false_per_rule=np.mean([n[B][0] for n in N0]),false_family=np.mean([n[B][1] for n in N0]),real_per_rule=bool(real[B][0]),real_family=bool(real[B][1])) for B in BU]).round(3).to_string(index=False))
z=R.iloc[EL].assign(inc_hits=H,lam=L); z['p']=poisson.sf(z.inc_hits-1,z.lam); print(z[z.inc_hits>0].sort_values('p').head(8)[['lab','tr_rate','inc_hits','lam','p','te_job']].to_string(index=False)); z.drop(columns=[c for c in ('q','key') if c in z]).to_parquet(f'/tmp/work/g12_{SYS}.parquet')
