"""When does node power (service processor, 20 s) change its behaviour, relative to the last heartbeat S?
Change point: the split of [S-30, S+30] min that maximises the two-segment Gaussian likelihood (own mean and variance, at least 6 samples each side); if the power readings stop for 3 min or more within the window, the last reading before the first such gap is used when it is earlier.
Placebo: the same search centred 45 min before S on the same traces (window S-75..S-15), where nothing should line up with the centre.
usage: p2_power_step.py MONTH..."""
import sys, numpy as np, pandas as pd
b=pd.read_parquet('/tmp/work/s3_base.parquet').set_index('i'); l=pd.read_parquet('/tmp/work/s7_losses.parquet')
def cp(t,p,c,W=1800,k=6):
    q=(t>=c-W)&(t<=c+W); t,p=t[q],p[q].astype(float)
    if len(t)<4*k: return np.nan,'few'
    g=np.flatnonzero(np.diff(t)>=180); gap=t[g[0]] if len(g) else (t[-1] if t[-1]<c+W-180 else np.nan)
    n=len(p); s=np.cumsum(p); s2=np.cumsum(p*p); i=np.arange(k,n-k); m1=s[i-1]/i; v1=s2[i-1]/i-m1**2+25; m2=(s[-1]-s[i-1])/(n-i); v2=(s2[-1]-s2[i-1])/(n-i)-m2**2+25; L=i*np.log(v1)+(n-i)*np.log(v2); j=i[np.argmin(L)]; x=(t[j-1]+t[j])/2
    v=p.var()+25; gain=n*np.log(v)-L.min()
    if gap==gap and gap<=x+60: return gap,'readings stop'
    return x,('step' if gain>20 else 'weak')
R=[]
for m in sys.argv[1:]:
    d=pd.read_parquet(f'/tmp/work/p1_{m}.parquet')
    for (k,u),x in d.groupby(['kind','uid']):
        S=x.S.iloc[0]; t,p=x.t.values,x.p.values
        for nm,c in (('real',S),('placebo',S-2700)):
            c_,w=cp(t,p,c); R.append((m,k,u,x.node.iloc[0],S,nm,(c_-c)/60,w))
R=pd.DataFrame(R,columns='m kind uid node S test off how'.split()); j=R.kind=='job'; R['inc']=np.where(j,b.inc.reindex(R.uid).values,np.nan); R.to_parquet('/tmp/work/p2_power.parquet')
def q(x): return dict(n=len(x),median=round(x.median(),2),p10=round(x.quantile(.1),2),p25=round(x.quantile(.25),2),p75=round(x.quantile(.75),2),p90=round(x.quantile(.9),2),within1=round((x.abs()<=1.5).mean(),3),within5=round((x.abs()<=5).mean(),3))
for k in ('job','loss'):
    for nm in ('real','placebo'):
        s=R[(R.kind==k)&(R.test==nm)&R.off.notna()]; print(k,nm,s.how.value_counts().to_dict(),q(s.off)); 
        if k=='job': g=s.groupby(['m','inc']).off.median(); print('   by incident',q(g))
