"""Are the incidents that event counting protects with long windows (3 and 24 hours) more than random units would protect? Marconi100, all seeds."""
import sys, json, numpy as np, pandas as pd
src=open('/mnt/project-files/paper2/toolkit/examples/m100.py').read(); src=src[:src.index('if SHIFTS:')].replace("Path(__file__).resolve().parents[1]","'/mnt/project-files/paper2/toolkit'").replace('R.to_csv(OUT / f"m100_choice_{NAME}.csv", index=False)','').replace('print(R.assign','0 and print(R.assign').replace('for ev in ("last", "history"):','for ev in ("history",):')
tag,early=sys.argv[1],float(sys.argv[2]); sys.argv=['x','/tmp/work','/tmp/work/fresco',tag,'0','0',json.dumps({'early':early,'name':'w'})]; exec(compile(src,'m100','exec'))
h=e=0; per=[]
for r in R[(R.standard=='events')&(R.pick!='none')].itertuples():
    later=A[(A["set"]==r.pick)&(A.budget==r.budget)&(A.fold==r.fold)&(A.part=="t")]; v=jc.evidence(later,job[job.block==r.fold],UNITS,W); h+=v['hits']; e+=v['expected']; per.append((r.fold,r.budget,r.pick,v['hits'],round(v['expected'],2),round(v['p'],3)))
print(tag,'window',early,'choices',len(per),'protected',h,'expected at random',round(e,1),'p<0.05 in',sum(x[5]<.05 for x in per)); print([x for x in per if x[3]])
