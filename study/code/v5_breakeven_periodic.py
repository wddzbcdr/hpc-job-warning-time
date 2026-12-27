"""Break-even precision of a warning 15 minutes ahead when jobs already write checkpoints at the best single interval of v4_policies.py (first 60% of the period)."""
import sys; src=open('/tmp/work/code/v4_policies.py').read(); sys.argv=['x','0.3']; exec(src[:src.index("for s,ck in CK.items():")])
BEST={'Marconi100':8,'Mira':8,'Theta':12,'Stampede':3}
for s,ck in CK.items():
    J,L=load(s); lo,hi=min(J.a.min(),L.S.min()),max(J.e.max(),L.S.max()); cut=lo+.6*(hi-lo); L=L[L.S<cut].copy(); L['inc']=jc.incidents(L.S.values,30); L['unit']=0; j=J[J.a<cut]; w=[jc.break_even(L,j,ck,jc.Window(),safe_every=x) for x in (None,BEST[s]*60,60)]; print(s,'incidents',L.inc.nunique(),{n:round(100*v['precision'],1) for n,v in zip(('none',f'every {BEST[s]} h','every hour'),w)},'percent')
