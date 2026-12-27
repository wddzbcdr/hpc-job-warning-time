"""Exploratory: distribution of the lag on Stampede. D = lag + U(0,10); nonparametric maximum likelihood on a grid, incidents as units; controls shown next to it."""
import numpy as np, pandas as pd
f=pd.read_parquet('/tmp/work/fresco/S_primary.parquet'); D=f.groupby('inc').D.median().values; G=np.r_[np.arange(0,31,1.),40,50,60,90,120,240,480,960,1440,2880,1e4]; rng=np.random.default_rng(0)
def fit(D):
    K=np.array([[(1. if g<=d+1e-9 and d<g+10.5 else 0.) if g<=30 else (1/10. *10 if abs(d-g)<=.6*g else 0) for g in G] for d in D]); K[K.sum(1)==0]=1e-9; w=np.ones(len(G))/len(G)
    for _ in range(3000): p=K*w; p/=p.sum(1,keepdims=True); w=p.mean(0)
    return w
w=fit(D); c=np.cumsum(w); q=lambda w,x: w[G>=x].sum(); print('median lag',G[np.argmax(c>=.5)],{x:round(q(w,x),2) for x in (1,2,3,5,8,10,15,30,60)})
B=[fit(rng.choice(D,len(D))) for _ in range(60)]; print('bootstrap',{x:tuple(np.round(np.quantile([q(b,x) for b in B],[.025,.975]),2)) for x in (1,2,3,5,10,15,30)},'median',np.quantile([G[np.argmax(np.cumsum(b)>=.5)] for b in B],[.025,.975]))
print('mass',{float(g):round(float(x),3) for g,x in zip(G,w) if x>.01})
