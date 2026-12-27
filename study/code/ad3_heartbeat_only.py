"""Review point 2: do the results against the loss change if only incidents with a heartbeat count (without those whose loss is the recorded end)?
AUROC of the three published models 15 to 90 minutes before the loss, and the job view of the two-views table. usage: ad3_heartbeat_only.py SEED OUT.csv"""
import sys
sys.path[:0] = ["/mnt/project-files/paper2/code"]
seed, out_file = int(sys.argv[1]), sys.argv[2]
s = open("/mnt/project-files/paper2/code/b11_eval.py").read()
s = s[:s.index("BINS=[(0,15)")]
sys.argv = ["b11_eval.py", str(seed)]
exec(compile(s, "b11", "exec"))
run = run.assign(dated=b.S.reindex(run.uid).notna().values)
rows = []
for name in "ABC":
    P = np.full(len(rk), np.nan)
    for q in range(153, 159):
        m, k = load("V0", q, name), np.flatnonzero(used & (rb == q))
        P[k] = m.predict_proba(X[name][k])[:, 1]
    for sample, sel in (("all", run), ("heartbeat", run[run.dated])):
        r = []
        for (u, n), x in sel[(sel.d >= 15) & (sel.d <= 90)].groupby(["uid", "n"]):
            f, z = x.b.iloc[0], P[x.i.values]
            w, a = P[CW[f]][:, :min(len(z), 5)].max(1), np.sort(z)[-1]
            r.append((x.inc.iloc[0], (w < a).mean() + .5 * (w == a).mean()))
        g = pd.DataFrame(r, columns=["inc", "auc"]).groupby("inc").auc.mean()
        bt = [g.values[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
        rows.append(dict(seed=seed, model=name, sample=sample, incidents=len(g), auc=g.mean(), lo=np.quantile(bt, .025), hi=np.quantile(bt, .975)))
import importlib
sys.path[:0] = ["/mnt/project-files/paper2/code"]
import settings
from settings import jc
T = "/dev/shm/tables/marconi100_"
job = pd.read_parquet(T + "losses.parquet")
job = job[(job.m > 0) & (job.block >= 153)].copy()
job["dated"] = job.by_heartbeat
N = int(round(pd.read_parquet(T + "blocks.parquet").units.mean()))
A = pd.read_parquet(f"{T}alerts_seed{seed}.parquet")
A, at, views = A[(A.part == "t") & (A.budget == 5)], pd.read_parquet(f"{T}alert_jobs_seed{seed}.parquet"), []
for name, g in A.groupby("set"):
    g = g[["unit", "t"]].drop_duplicates()
    aj = at.merge(g, on=["unit", "t"])[["t", "job", "nodes"]]
    for sample, d in (("all", job), ("heartbeat", job[job.dated])):
        for lead in (15, 30, 60):
            e = jc.evidence(g, d, N, jc.Window(late=lead), aj)
            views.append(dict(seed=seed, model=name, sample=sample, lead=lead, incidents=d.inc.nunique(), hits=e["hits"], expected=e["expected"]))
pd.DataFrame(rows).to_csv(out_file, index=False)
pd.DataFrame(views).to_csv(out_file.replace(".csv", "_views.csv"), index=False)
print(pd.DataFrame(rows).round(3).to_string()); print(pd.DataFrame(views).round(2).to_string())
