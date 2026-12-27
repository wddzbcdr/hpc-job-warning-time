"""Node 927, 19 April 2022: were the short failures caused by the node? Compare the same users' jobs that did and did not include the node."""
import sys; sys.path.insert(0, "/tmp/work/code")
from common import *
J = pd.read_parquet("/tmp/work/jobs_22-04.parquet").drop_duplicates(["job", "a", "e", "node"]); c = int(pd.Timestamp("2022-04-19 00:16:39", tz="UTC").timestamp())
J["state"] = J.state.astype(str); bad = set(J[(J.node == 927)].job); Q = J.drop_duplicates(["job", "a", "e"]).copy(); Q["with927"] = Q.job.isin(set(J[(J.node == 927) & (J.a > c - 600) & (J.a < c + 3600)].job)); Q["dur"] = Q.e - Q.a
for u in (182, 1540, 648):
    q = Q[(Q.user == u) & (Q.a > c - 24 * 3600) & (Q.a < c + 24 * 3600)]; print("user", u, "jobs within a day", len(q)); print(q.groupby(["with927", "state"]).agg(n=("job", "size"), dur_med=("dur", "median"), first=("a", lambda v: round((v.min() - c) / 60, 1)), last=("a", lambda v: round((v.max() - c) / 60, 1)), nn=("nn", "median")).to_string())
    print("   around the burst:"); r = q[(q.a > c - 1800) & (q.a < c + 5400)].sort_values("a"); print(pd.DataFrame(dict(start_min=((r.a - c) / 60).round(1), dur_s=r.dur, state=r.state, nn=r.nn, with927=r.with927)).head(45).to_string())
x = J[(J.node == 927) & (J.a > c)].sort_values("a"); print("jobs on the node after the burst:", len(x)); print(pd.DataFrame(dict(start_h=((x.a - c) / 3600).round(2), dur_s=x.e - x.a, state=x.state, nn=x.nn, user=x.user)).iloc[17:24].to_string())
