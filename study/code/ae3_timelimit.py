"""Addendum Y2: does the field "timelimit" of the Stampede job table behave like the time that the user requested?

usage: ae3_timelimit.py JOBS_FILE OUT.csv"""
import sys

import pandas as pd

j = pd.read_parquet(sys.argv[1], columns=["jid", "a", "e", "lim", "st"]).drop_duplicates("jid")
top = j.lim.value_counts(normalize=True).head(6)
out = [dict(what="share of jobs", limit_min=k, value=v, jobs=len(j)) for k, v in top.items()]
t = j[(j.st == "TIMEOUT") & (j.lim > 0)]
r = (t.e - t.a) / 60 / t.lim
out += [dict(what=f"run time of TIMEOUT jobs / limit, quantile {q}", limit_min=None, value=r.quantile(q), jobs=len(t)) for q in (.05, .5, .95)]
o = pd.DataFrame(out)
o.to_csv(sys.argv[2], index=False)
print(o.round(4).to_string(index=False))
