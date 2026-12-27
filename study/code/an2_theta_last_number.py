"""Theta: the public job table cuts the list of nodes of a job after 2,048 characters, and the last number of a cut list can itself be cut ("3659,366" for
"3659,3665"). Lists are in ascending order, so a last number below the one before it names a wrong node. How many warnings and losses were given to a job
through such a node, and do the choices change without them?

usage: an2_theta_last_number.py TABLES OUT_TABLES OUT.csv     (reads the public job table in the reduced form of t3_load.py)
then: toolkit/examples/alcf.py theta OUT_TABLES OUT"""
import shutil
import sys

import pandas as pd

T, O, CSV = sys.argv[1:4]
raw = pd.read_parquet("/tmp/alcf/red/theta_jobs.parquet").sort_values("a").reset_index(drop=True)
jobs = pd.read_parquet(T + "/theta_jobs.parquet")
assert len(raw) == len(jobs) and (raw.a.values == jobs.a.values).all()          # the tables number the jobs by these rows

cut = raw[raw.cut]
parts = cut.LOCATION.str.rsplit(",", n=1)
last, before = parts.str[1], pd.to_numeric(parts.str[0].str.rsplit(",", n=1).str[-1].str.split("-").str[-1])
single = last.str.fullmatch(r"\d+")
number = pd.to_numeric(last.where(single))
wrong = number[number <= before].astype(int)                                    # job -> node that it did not hold
unclear = int(((number > before) & (number < 1000)).sum())                      # the number before is small as well, so a cut would not show

A, L = pd.read_parquet(T + "/theta_alerts.parquet"), pd.read_parquet(T + "/theta_losses.parquet")
bad = A.unit.to_numpy() == wrong.reindex(A.job).to_numpy()
row = dict(jobs_with_a_cut_list=len(cut), last_part_is_a_single_number=int(single.sum()), last_number_names_a_wrong_node=len(wrong), last_number_unclear=unclear,
           warnings=len(A), warnings_on_the_wrong_node=int(bad.sum()), warnings_with_a_job=int((A.job >= 0).sum()),
           losses=len(L), losses_on_the_wrong_node=int((L.unit.to_numpy() == wrong.reindex(L.job.astype(int)).to_numpy()).sum()))
A.loc[bad, "job"], A.loc[bad, "nodes"] = -1, 0.0
A.to_parquet(O + "/theta_alerts.parquet")
for k in ("theta_jobs.parquet", "theta_events.parquet", "theta_losses.parquet", "theta_meta.json"):
    shutil.copy(f"{T}/{k}", f"{O}/{k}")
pd.DataFrame([row]).to_csv(CSV, index=False)
print(pd.Series(row).to_string())
