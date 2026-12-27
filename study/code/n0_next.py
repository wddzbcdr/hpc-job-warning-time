"""Addendum D: shared code. Same signals, two uses: to protect the running job, or to steer the next one. classify() gives, for every interrupted job, whether its failing hardware had a signal in the 24 h before the job started (before), or first showed one while the job ran and at least 15 min before the loss (during), and the same for the whole pattern moved by -14, -7, +7, +14 days."""
import numpy as np, pandas as pd
SH=[-14,-7,7,14]; D1=86400.
def classify(J,sig,X=900.,back=D1):
    """J: columns hw, a, S, inc (seconds); sig: dict hw -> sorted signal times"""
    kill={k:np.sort(x.values) for k,x in J.groupby('hw').S}; out=[]; e0=np.zeros(0)
    def look(e,a,S): 
        b=np.searchsorted(e,a,'left')>np.searchsorted(e,a-back,'left'); d=(not b) and S-X>a and np.searchsorted(e,S-X,'right')>np.searchsorted(e,a,'left'); return b,d
    for u,h,a,S,c in J[['u','hw','a','S','inc']].itertuples(index=False):
        e=sig.get(h,e0); b,d=look(e,a,S); cb,cd=[],[]
        for s in SH:
            o=s*D1; k=kill[h]
            if ((k>=a+o-back-D1)&(k<=S+o+D1)).any(): continue
            y=look(e,a+o,S+o); cb.append(y[0]); cd.append(y[1])
        out.append((u,h,c,b,d,np.mean(cb) if cb else np.nan,np.mean(cd) if cd else np.nan,len(cb),S-a))
    return pd.DataFrame(out,columns='u hw inc before during c_before c_during shifts ran'.split())
def report(R,name,rng=np.random.default_rng(0),n=2000):
    """per job: the failing hardware of one job may be several units: any unit counts"""
    g=R.groupby('u').agg(inc=('inc','first'),before=('before','max'),during=('during','max'),c_before=('c_before','max'),c_during=('c_during','max')); g.loc[g.before,'during']=False; q=g[g.c_before.notna()].copy(); q['xb']=q.before-q.c_before; q['xd']=q.during-q.c_during; I=q.groupby('inc')[['before','during','c_before','c_during','xb','xd']].mean(); d=(I.xb-I.xd).values
    bt=np.array([[I.xb.values[i].mean(),I.xd.values[i].mean(),d[i].mean()] for i in (rng.integers(0,len(I),len(I)) for _ in range(n))]); f=lambda k:f'{np.quantile(bt[:,k],.025):+.3f} to {np.quantile(bt[:,k],.975):+.3f}'
    print(f'{name}: jobs {len(g)} incidents {g.inc.nunique()} | before {int(g.before.sum())}, during {int(g.during.sum())}, neither {int((~g.before&~g.during).sum())} | with a control {len(q)} jobs, {len(I)} incidents'); print(f'   per incident: before {I.before.mean():.3f} (control {I.c_before.mean():.3f}) excess {I.xb.mean():+.3f} [{f(0)}]; during {I.during.mean():.3f} (control {I.c_during.mean():.3f}) excess {I.xd.mean():+.3f} [{f(1)}]; difference {d.mean():+.3f} [{f(2)}]')
    return dict(name=name,jobs=len(g),incidents=int(g.inc.nunique()),before=int(g.before.sum()),during=int(g.during.sum()),xb=I.xb.mean(),xd=I.xd.mean(),diff=d.mean(),lo=np.quantile(bt[:,2],.025),hi=np.quantile(bt[:,2],.975))
