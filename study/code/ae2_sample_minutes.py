"""Addendum Y2: how far do the sample times of Stampede lie before the start of their own job?

Sample times are full minutes, job times are in seconds. usage: ae2_sample_minutes.py USAGE_FILE JOBS_FILE OUT.csv"""
import sys

import pandas as pd

r = pd.read_parquet(sys.argv[1], columns=["t", "jid"])
a = pd.read_parquet(sys.argv[2], columns=["jid", "a"]).drop_duplicates("jid")
m = r.merge(a, on="jid")
early = m.a - m.t
o = pd.DataFrame([dict(month=sys.argv[1].split("/")[-1][:7], samples=len(r), matched=len(m), on_full_minute=(r.t % 60 == 0).mean(),
                       before_start=(early > 0).mean(), largest_s=early.max())])
o.to_csv(sys.argv[3], index=False)
print(o.to_string(index=False))
