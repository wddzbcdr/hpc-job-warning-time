"""How old were the interrupted jobs when their node was lost, and how many were started on a node that was already silent?"""
import numpy as np, pandas as pd
b = pd.read_parquet("/tmp/work/s3_base.parquet"); b = b[b.S.notna()].copy(); b["age"] = (b.S - b.a) / 60
print("job runs with a last sign of life", len(b), "incidents", b.inc.nunique())
c = pd.cut(b.age, [-1e9, -30, -5, 0, 5, 15, 30, 60, 240, 1440, 1e9]); print(pd.DataFrame(dict(jobs=c.value_counts(sort=False), incidents=b.groupby(c, observed=False).inc.nunique())).to_string())
d = b[b.age < 0]; print("started after the last sign of life:", len(d), "jobs", d.inc.nunique(), "incidents; by incident", d.groupby("inc").size().sort_values(ascending=False).head(8).to_dict(), "run time recorded (min) q", d.run.quantile([.1, .5, .9]).round(1).tolist(), "users", d.user.nunique())
big = b.groupby("inc").size().sort_values(ascending=False).head(4).index
for i in big:
    g = b[b.inc == i]; print("incident", i, pd.to_datetime(g.e.min(), unit="s"), "jobs", len(g), "users", g.user.nunique(), "started after silence", int((g.age < 0).sum()), "age q", g.age.quantile([.1, .25, .5, .75, .9]).round(1).tolist(), "S->E", g.sil.quantile([.1, .5, .9]).round(1).tolist())
r = b[~b.inc.isin(big[:3])]; print("other incidents: jobs", len(r), "started after silence", int((r.age < 0).sum()), "incidents", r[r.age < 0].inc.nunique(), "age q", r.age.quantile([.1, .25, .5, .75, .9]).round(1).tolist())
b["nh"] = b.nn * (b.S - b.a).clip(lower=0) / 3600; b["nhrec"] = b.nn * b.run / 60; print("node-hours of work lost up to the last sign of life", round(b.nh.sum()), "recorded", round(b.nhrec.sum()))
