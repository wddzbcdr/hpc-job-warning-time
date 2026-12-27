"""Which months of the job table carry exit_code, derived_ec, state_reason, restart_cnt? And how do they relate to job_state?"""
import glob, re, sys, pandas as pd, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
C = ["job_state", "exit_code", "derived_ec", "state_reason", "restart_cnt", "requeue", "run_time", "resv_name", "end_time", "start_time"]
def f1(f):
    m = re.search(r"year_month=([\d-]+)", f)[1]; d = pq.read_table(f, columns=C).to_pandas(); r = dict(month=m, n=len(d), **{c: round(float(d[c].notna().mean()), 3) for c in C[1:8]}); r["restart>0"] = int((d.restart_cnt.fillna(0) > 0).sum())
    e = d[d.state_reason.notna()]; return r, e.groupby(["job_state", "state_reason"]).size().reset_index(name="n").assign(month=m), e[e.job_state.isin(["FAILED", "CANCELLED", "NODE_FAIL"])].groupby(["job_state", "exit_code"]).size().reset_index(name="n")
if __name__ == "__main__":
    F = [f for f in sorted(glob.glob("/tmp/work/raw/*/**/a_0.parquet", recursive=True)) if "job_table" in f]
    with ProcessPoolExecutor(4) as x: R = list(x.map(f1, F))
    print(pd.DataFrame([r[0] for r in R]).to_string()); S = pd.concat([r[1] for r in R]); print(S.groupby(["job_state", "state_reason"]).n.sum().sort_values(ascending=False).head(60).to_string()); X = pd.concat([r[2] for r in R]); print(X.groupby(["job_state", "exit_code"]).n.sum().sort_values(ascending=False).groupby(level=0).head(12).to_string())
