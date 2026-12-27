"""Priority 3, weighted by work. Upper bound of what a perfect warning could save: a checkpoint X minutes before the loss cuts the lost work of a job from its age to X. No periodic checkpoints assumed; second line: hourly checkpoints."""
import numpy as np, pandas as pd, json
b = pd.read_parquet("/tmp/work/s3_base.parquet"); t = b[b.period == "test period"].copy(); t["age"] = ((t.ref - t.a) / 60).clip(lower=0); t["nh"] = t.nn * t.age / 60; print("test period: jobs", len(t), "incidents", t.inc.nunique(), "lost node-hours", round(t.nh.sum()), "; top incident share", round(t.groupby("inc").nh.sum().max() / t.nh.sum(), 2), "; top job share", round(t.nh.max() / t.nh.sum(), 2))
for ck in (None, 60, 240):
    lost = t.age if ck is None else np.minimum(t.age, t.age % ck); W = (t.nn * lost / 60).sum(); r = []
    for x in (5, 15, 30, 60):
        s = (t.nn * (lost - x).clip(lower=0) / 60); r.append((x, round(s.sum() / W, 3), round(s[t[f"poss{x}"]].sum() / W, 3)))
    print("checkpoint interval", ck, "lost node-hours", round(W), "| X: share saved if every job were warned; share saved if warned only where an alert was possible in the replay", r)
g = t.groupby("inc").agg(jobs=("i", "size"), nh=("nh", "sum")).sort_values("nh", ascending=False); print(g.head(6).to_string()); print("jobs with zero age (started on a node already lost)", int((t.age == 0).sum()), "; share of jobs with age <15 min", round((t.age < 15).mean(), 3), "of node-hours", round(t[t.age < 15].nh.sum() / t.nh.sum(), 4))
