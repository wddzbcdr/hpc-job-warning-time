"""Addendum G, extra check: how often would each standard deploy a model whose alerts carry no information? The alerts of the released models are moved by a random time offset inside every block (circular), which keeps their clustering over nodes and time but breaks any link with failures.
usage: g7_null.py SCORES.npz TAG SHIFTS"""
import sys; TAG=sys.argv[2]; NS=int(sys.argv[3]); sys.path.insert(0,'/tmp/work/code'); from g5_control import *
FL={}
for c,(S,info) in TG.items():
    k=np.array([s for s,u in S.items() for _ in u],'i8'); u=np.array([x for s,v in S.items() for x in v],'i8'); o=np.argsort(k,kind='stable'); FL[c]=(k[o],u[o],np.array([i[1] for i in info]))
def fast(k):
    k=np.sort(k); o={}
    for c,(sk,su,g) in FL.items():
        j=np.minimum(np.searchsorted(k,sk),max(len(k)-1,0)); m=(k[j]==sk) if len(k) else np.zeros(len(sk),bool); u=np.unique(su[m]); o[c]=(len(u),len(np.unique(g[u])))
    return o
RG={b:(int(np.flatnonzero(block==b)[0]),int(np.flatnonzero(block==b)[-1])+1) for b in BL}; rng=np.random.default_rng(0)
O=pd.read_parquet(f'/tmp/work/b6_{TAG}.parquet'); O=O[(O.cost=='merged')&O.budget.isin(BU)]; al={}
for r in O.itertuples():
    i='ABC'.index(r.set)
    for p,b in (('v',r.fold-1),('t',r.fold)):
        ix=np.flatnonzero(B_==b); s=Q[ix,i+3*(p=='v')]; k=key[ix[s>r.th]]; al[r.fold,r.set,r.budget,p]=k[thin(k//T,k%T)] if len(k) else k
out=[]
for r in O.itertuples():
    hist={**{b:(al[153,r.set,r.budget,'v'] if b==152 else al[b,r.set,r.budget,'t']) for b in range(152,r.fold-1)},r.fold-1:al[r.fold,r.set,r.budget,'v']}
    for e,bl in (('last',[r.fold-1]),('history',sorted(hist))):
        if not sum(len(hist[b]) for b in bl): continue
        L={}
        for nm,c,lev,ix in STD: L[nm]=int(lim95(np.concatenate([1-np.exp(len(hist[b])*np.log1p(-np.minimum(PR[c,lev][b],M[b]-1)/M[b])) for b in bl]).astype('f8')))
        dep={nm:0 for nm in L}; tot={nm:[] for nm in L}
        for s in range(NS+1):
            H={}
            for b in bl:
                k=hist[b]; lo,hi=RG[b]
                if s and len(k): k=(k//T)*T+lo+((k%T)-lo+int(rng.integers(96,hi-lo-96)))%(hi-lo)
                h=fast(k)
                for c,v in h.items(): H[c]=(H.get(c,(0,0))[0]+v[0],H.get(c,(0,0))[1]+v[1])
            for nm,c,lev,ix in STD:
                if s==0: out.append((r.fold,r.budget,r.set,e,nm,'real',H[c][ix],L[nm],float(H[c][ix]>L[nm])))
                else: dep[nm]+=H[c][ix]>L[nm]; tot[nm].append(H[c][ix])
        for nm in L: out.append((r.fold,r.budget,r.set,e,nm,'shifted',float(np.mean(tot[nm])),L[nm],dep[nm]/NS)); out.append((r.fold,r.budget,r.set,e,nm,'shift95',float(np.quantile(tot[nm],.95)),L[nm],np.nan))
D=pd.DataFrame(out,columns='fold budget set evidence std what hits limit deploy'.split()); D.to_parquet(f'/tmp/work/g7_{TAG}.parquet'); x=D[D.what!='shift95']; print(TAG); print('share of cases in which the standard would deploy the model'); print(x.groupby(['what','evidence','std']).deploy.mean().unstack().round(3).to_string()); print(x[x.what=='shifted'].groupby(['set','evidence','std']).deploy.mean().unstack().round(3).to_string())
p=D.pivot_table(index=['fold','budget','set','evidence','std'],columns='what',values='hits').reset_index(); p['beats']=p.real>p.shift95; print('real alerts above the 95% point of their own shifted copies'); print(p.groupby(['evidence','std','set']).beats.agg(['sum','size']).unstack().to_string())
