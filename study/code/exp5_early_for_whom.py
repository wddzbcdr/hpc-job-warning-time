"""Experiment 5: for each alert that is in time for a node event, is it also before the end of the job on that node?
Independent of exp4b: starts from the alert table, looks up every job that overlaps the alert slot, and compares end times in seconds."""
import sys, glob, json; sys.path.insert(0, "/tmp/work/code")
from common import *
J = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
J = J[J.node.isin(set(nodes))].drop_duplicates(["job", "a", "e", "node"]); J["state"] = J.state.astype(str)
A = ALERTS[ALERTS.kind == "timely"].copy(); A["close"] = (A.t + t0 + 1) * 900; A["on"] = (A.ev.astype(int) + t0) * 900; A["aid"] = np.arange(len(A))
X = A[["aid", "set", "bud", "node", "t", "close", "on"]].merge(J, on="node"); X = X[(X.a < X.close) & (X.e > X.close - 900)]  # jobs that overlap the alert slot
X["alive"] = X.e > X.close
g = X.groupby("aid"); nfz = X[X.state == "NODE_FAIL"].groupby("aid").agg(nf_end=("e", "max"), nf_after_alert=("alive", "any"))
r = A.set_index("aid").join(g.agg(jobs=("job", "size"), alive=("alive", "any"))).join(nfz)
r["nf"] = r.nf_end.notna(); r["nf_minus_alert"] = (r.nf_end - r.close) / 60; r["nf_minus_onset"] = (r.nf_end - r.on) / 60; r["lead_label"] = (r.on - r.close) / 60; r["day"] = pd.to_datetime(r.on, unit="s").dt.strftime("%Y-%m-%d")
print(WIN); print(r.groupby(["set", "bud"]).agg(timely=("node", "size"), job_overlaps_slot=("jobs", "count"), some_job_alive_at_alert=("alive", lambda v: int((v == True).sum())), nodefail_job=("nf", "sum"), nodefail_still_running=("nf_after_alert", lambda v: int((v == True).sum())), med_label_lead=("lead_label", "median"), med_jobend_minus_alert=("nf_minus_alert", "median")).to_string())
q = r[(r.set == "B") & (r.bud == 5)]; print("B_5 by day:"); print(q.groupby("day").agg(n=("node", "size"), nf=("nf", "sum"), alive=("alive", lambda v: int((v == True).sum())), lead=("lead_label", "median"), jobend=("nf_minus_alert", "median"), jmin=("nf_minus_alert", "min"), jmax=("nf_minus_alert", "max")).to_string())
