"""Selection period only (first 60%): which of the 32 rules concentrate on failing hosts at all, whatever their number of notifications?"""
import sys; src=open('/tmp/work/code/k1_stampede.py').read(); src=src[:src.index("first,last=L[L.S<cut]")]; sys.argv=['x','0','150']; exec(compile(src,'k1','exec'))
first=L[L.S<cut]; rows=[]
for k,v in seen.items():
    if not len(v): continue
    e=jc.evidence(v,first,units,W); h,p=jc.caught(v,first,units,W); rows.append((k,round(rate[k],2),len(v),e['hits'],round(e['expected'],1),e['jobs'],round(h.mean(),4),round(p.mean(),4),round(h.mean()/max(p.mean(),1e-9),2)))
print(pd.DataFrame(rows,columns='rule per_day alerts inc_hit inc_expected jobs_hit loss_hit loss_expected ratio'.split()).sort_values('ratio',ascending=False).to_string(index=False)); L.to_parquet(P+'k_losses.parquet')
