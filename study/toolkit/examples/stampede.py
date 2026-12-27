"""Stampede with the toolkit only: which learned model do the tests deploy, and what does it do later?

Three models (inputs: node use, job history, both), three random seeds, six notification budgets. Thresholds and choices use
the middle 30% of the period, the last 40% is scored once. The job table names only failures that hit a job, so counting
node events is not possible here.
usage: stampede.py DATA_DIR OUT_DIR [settings as JSON, see alcf.py]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import jobclock as jc
import systems

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SET = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
NAME = "stampede" + ("_" + SET["name"] if "name" in SET else "")
W = jc.Window(**{k: SET[k] for k in ("early", "late", "incident_gap", "merge", "guard") if k in SET})
ANY = SET.get("credit", "job") == "job"
CHECKPOINT = systems.checkpoint("stampede", share=SET.get("share", systems.SHARE))
TESTS = ["saved", "saved_low", "saved_high", "spent"]

meta = json.load(open(DATA / "stampede_meta.json"))
start, cut, t1 = meta["start"], meta["cut"], meta["t1"]
A = pd.read_parquet(DATA / "stampede_alerts.parquet")
jobs = pd.read_parquet(DATA / "stampede_jobs.parquet")
losses = pd.read_parquet(DATA / "stampede_losses.parquet")             # nodes whose telemetry stopped before the job ended
lost = pd.read_parquet(DATA / "stampede_lost_jobs.parquet")            # every job that ended with NODE_FAIL, for the bill
for d in (losses, lost):
    d["S"] += 60 * SET.get("shift_S", 0)
    d["inc"] = jc.incidents(d.S.values, W.incident_gap)
INTERVAL = (60.0 * SET["hours"] if "hours" in SET
            else SET.get("factor", 1) * systems.interval(jobs, lost[lost.a.notna()], cut, CHECKPOINT))
part = lambda d, lo, hi: d[(d.S >= lo) & (d.S < hi)]
first, last, lost_first, lost_last = part(losses, start, cut), part(losses, cut, t1), part(lost, start, cut), part(lost, cut, t1)
worth = jc.break_even(lost_first, jobs[(jobs.a >= start) & (jobs.a < cut)], CHECKPOINT, W, safe_every=INTERVAL if ANY else None)
print(f"incidents: selection {first.inc.nunique()} (all lost jobs {lost_first.inc.nunique()}), later {last.inc.nunique()} "
      f"({lost_last.inc.nunique()}); break-even precision {worth['precision']:.4f}")


def table(cands, where, bill_on, units):
    aj = {k: g[["t", "job", "nodes"]] for k, g in cands.items()}
    if not ANY:
        return jc.score(cands, where, units, W, checkpoint=CHECKPOINT, typical=worth["benefit"],
                        spent={k: jc.actions(g, CHECKPOINT, W)[1] for k, g in aj.items()})
    t = jc.score(cands, where, units, W, alert_jobs=aj)
    for k, g in aj.items():
        _, spent, v = jc.bill(g, bill_on, CHECKPOINT, INTERVAL, W)
        t.loc[k, TESTS] = v.sum(), jc.gamma_lower(v.values), jc.gamma_upper(v.values, worth["benefit"]), spent
    return t


rows, scores = [], []
for (seed, b), g in A[A.part == "cand"].groupby(["seed", "budget"]):
    t = table({m: x for m, x in g.groupby("model")}, first, lost_first, meta["n_units"])
    scores.append(t.assign(seed=seed, budget=b))
    chance = t.drop(columns=TESTS)
    for std, k in (("jobs", jc.choose(chance, family=1)[0]), ("test 1", jc.choose(chance)[0]), ("tests 1 and 2", jc.choose(t)[0])):
        r = dict(seed=seed, budget=b, standard=std, pick=k or "none", later=0, expected=0.0, saved=0.0, spent=0.0,
                 checkpoints=0, alerts=0, notifications=0, days=meta["days_later_with_data"])
        if k:
            x = A[(A.part == "later") & (A.seed == seed) & (A.budget == b) & (A.model == k)]
            q = table({k: x}, last, lost_last, meta["n_units_later"]).iloc[0]
            r.update(later=int(q.hits), expected=q.expected, p=q.p, saved=q.saved, spent=q.spent, alerts=len(x),
                     checkpoints=jc.actions(x[["t", "job", "nodes"]], CHECKPOINT, W)[0], notifications=jc.notifications(x.t.values, W))
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(OUT / f"{NAME}_choice.csv", index=False)
pd.concat(scores).to_csv(OUT / f"{NAME}_scores.csv")
print(R[R.pick != "none"].round(3).to_string(index=False))
print(R.assign(deployed=R.pick != "none").groupby(["standard", "seed"], sort=False)[["deployed", "later", "expected", "saved", "spent"]].sum().round(2).to_string())
used, spent, still = jc.schedule_cost(jobs[(jobs.a >= cut) & (jobs.a < t1)], lost_last, CHECKPOINT, INTERVAL)
print(f"last part: checkpoints every {INTERVAL / 60:g} hours cost {100 * spent / used:.3f}% of the node-hours used, "
      f"failures still destroy {100 * still / used:.3f}%")
