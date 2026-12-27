"""Experiment 9 (exploratory): node-days on which jobs of several users fail although the same users' jobs on other nodes do not.
Expected failures of a job = failure share of the same user's jobs on the same day that did not touch the node. Placebo: outcomes shuffled among the jobs of a user-day."""
import sys, glob; sys.path.insert(0, "/tmp/work/code")
from common import *
from scipy.stats import poisson
MAXN = 16
D = pd.concat([pd.read_parquet(f, columns=["job", "node", "a", "e", "state", "nn", "user"]) for f in sorted(glob.glob("/tmp/work/jobs_*.parquet"))], ignore_index=True)
D = D[(D.nn <= MAXN) & (D.node < 1000)].drop_duplicates(["job", "a", "e", "node"]); st = D.state.astype(str); D = D[st.isin(["COMPLETED", "FAILED", "NODE_FAIL", "TIMEOUT"])].copy(); D["bad"] = D.state.astype(str).isin(["FAILED", "NODE_FAIL"]); D["day"] = (D.e // 86400).astype("i4")
D["j"] = D.groupby(["job", "a", "e"], sort=False).ngroup(); D["ud"] = D.groupby(["user", "day"], sort=False).ngroup()
Jx = D.drop_duplicates("j").set_index("j").sort_index(); print("node-job rows", len(D), "jobs", len(Jx), "failed", round(Jx.bad.mean(), 3), "users", D.user.nunique())
def scan(bad_of_job):
    b = bad_of_job[D.j.values]; d = pd.DataFrame(dict(ud=D.ud.values, node=D.node.values, day=D.day.values, b=b)); N_ = np.bincount(Jx.ud.values); F_ = np.bincount(Jx.ud.values, weights=bad_of_job)
    g = d.groupby(["node", "day", "ud"]).agg(n=("b", "size"), f=("b", "sum")).reset_index(); g["No"] = N_[g.ud] - g.n; g["Fo"] = F_[g.ud] - g.f; g = g[g.No >= 5]     # at least five control jobs elsewhere
    g["p"] = (g.Fo + 0.5) / (g.No + 1); g["E"] = g.n * g.p; g["xu"] = (g.f > 0) & (g.p < 0.2)
    h = g.groupby(["node", "day"]).agg(O=("f", "sum"), E=("E", "sum"), n=("n", "sum"), users=("xu", "sum")).reset_index(); h["pv"] = poisson.sf(h.O - 1, h.E); return h
H = scan(Jx.bad.values.astype(float)); rng = np.random.default_rng(1); print("node-days with matched jobs", len(H))
def shuffle():
    o = np.lexsort((rng.random(len(Jx)), Jx.ud.values)); s = np.argsort(Jx.ud.values, kind="stable"); v = np.empty(len(Jx)); v[s] = Jx.bad.values[o]; return v
Pl = [scan(shuffle()) for _ in range(3)]
for th in (1e-3, 1e-4, 1e-6):
    for u in (1, 2, 3):
        c = ((H.pv < th) & (H.users >= u) & (H.O >= 3)); pl = [int(((p.pv < th) & (p.users >= u) & (p.O >= 3)).sum()) for p in Pl]; print(f"p<{th:g}, users>={u}, >=3 failures: node-days {c.sum()} (placebo {pl}), nodes {H[c].node.nunique()}, days {H[c].day.nunique()}, failed jobs {int(H[c].O.sum())}, expected {H[c].E.sum():.0f}")
H.to_parquet("/tmp/work/matched_node_days.parquet")
x = H[(H.pv < 1e-4) & (H.users >= 2) & (H.O >= 3)].sort_values("O", ascending=False).head(15); x["date"] = pd.to_datetime(x.day * 86400, unit="s").dt.strftime("%Y-%m-%d"); print(x.round(3).to_string())
