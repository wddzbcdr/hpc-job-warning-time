"""Experiment 9i: do simple system metrics stand out on the flagged nodes when the failures start? Rank among all nodes at the same 15-minute slot (0 = lowest, 1 = highest), averaged over the span; control = the same node seven days earlier or later."""
import numpy as np, pandas as pd, sys
R = pd.read_parquet("/tmp/work/exp9g.parquet"); F = pd.read_parquet("/tmp/work/strict_node_days.parquet"); F["m"] = pd.to_datetime(F.day * 86400, unit="s").dt.strftime("%y-%m"); L = []
D = pd.read_parquet("/tmp/work/rows.parquet", columns=["node", "a", "e", "bad"]); D["day"] = D.a // 86400
for m in ("22-06", "22-07", "22-09"):
    y, mo = 2000 + int(m[:2]), int(m[3:]); A = int(np.datetime64(f"{y}-{mo:02d}-01", "s").astype("i8")) // 900 - 96; f = F[F.m == m]; X = D[D.bad].merge(f[["node", "day"]], on=["node", "day"]).groupby(["node", "day"]).agg(t0=("a", "min"), t1=("e", "max")).reset_index(); M = {k: np.load(f"/tmp/work/pages/{k}_{m}.npy") for k in ("part_max_used", "disk_free", "proc_total", "boottime")}
    for r in X.itertuples():
        o = dict(node=r.node, date=pd.Timestamp(r.day * 86400, unit="s").strftime("%Y-%m-%d")); i, j = r.t0 // 900 - A, r.t1 // 900 - A + 1
        for k in ("part_max_used", "disk_free", "proc_total"):
            for nm, sh in (("", 0), ("_w", -672 if i > 672 + 96 else 672)):
                w = M[k][:, max(i + sh, 0):j + sh]; s = np.nanmedian(w, 1) if w.shape[1] else np.full(1000, np.nan); v = s[r.node]; o[k + nm] = np.nan if not np.isfinite(v) else round(float((s[np.isfinite(s)] < v).mean() + .5 * (s[np.isfinite(s)] == v).mean()), 3)
            b = M[k][r.node, max(i - 4, 0):i]; o[k + "_v"] = round(float(np.nanmedian(M[k][r.node, max(i, 0):j])), 1)
        bt = M["boottime"][r.node]; a0 = bt[max(i - 1, 0)]; later = bt[j:]; ch = np.flatnonzero(np.isfinite(later) & (np.abs(later - a0) > 600)); o["uptime_d"] = round((r.t0 - a0) / 86400, 1); o["reboot_after_d"] = round((later[ch[0]] - r.t1) / 86400, 1) if len(ch) else None; L.append(o)
L = pd.DataFrame(L); print(len(L)); print("median rank in the span | a week apart"); [print(k, round(L[k].median(), 3), round(L[k + "_w"].median(), 3), "share above 0.95:", round((L[k] > .95).mean(), 3), round((L[k + "_w"] > .95).mean(), 3), "below 0.05:", round((L[k] < .05).mean(), 3), round((L[k + "_w"] < .05).mean(), 3)) for k in ("part_max_used", "disk_free", "proc_total")]
print("uptime median d", L.uptime_d.median(), "| fleet uptime?"); print(L.to_string()); L.to_parquet("/tmp/work/exp9i.parquet")
