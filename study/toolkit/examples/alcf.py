"""Mira, Theta or Intrepid with the toolkit only: which warning rule does each evaluation standard deploy, and what does it do later?

The first 60% of the period selects, the last 40% is scored once.
usage: alcf.py mira|theta|intrepid DATA_DIR OUT_DIR [settings as JSON]

settings  early, late, incident_gap, merge, guard : see jobclock.Window
          share    share of the memory that a checkpoint writes (0.3)
          hours    interval between the checkpoints that jobs write anyway (default: the best one before the later part)
          factor   multiplies the default interval
          shift_S  error of the loss time in minutes
          ended_within  only jobs whose record ended at most so many minutes after the loss
          credit   "job": a warning on any unit of the job counts, and test 2 is the bill on top of the schedule;
                   "unit": the first version of the tests: only the failing unit counts, and test 2 credits only
                   warnings inside the window but charges all of them
          name     suffix of the output files"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import jobclock as jc
import systems

SYSTEM, DATA, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
SET = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
NAME = SYSTEM + ("_" + SET["name"] if "name" in SET else "")
BUDGETS, DAY = (0.1, 0.25, 0.5, 1, 2, 5), 86400.0
W = jc.Window(**{k: SET[k] for k in ("early", "late", "incident_gap", "merge", "guard") if k in SET})
ANY = SET.get("credit", "job") == "job"
CHECKPOINT = systems.checkpoint(SYSTEM, share=SET.get("share", systems.SHARE))
TESTS = ["saved", "saved_low", "saved_high", "spent"]

meta = json.load(open(DATA / f"{SYSTEM}_meta.json"))
t0, t1, cut, units = meta["t0"], meta["t1"], meta["cut"], int(meta["n_units"])
losses = pd.read_parquet(DATA / f"{SYSTEM}_losses.parquet").sort_values("S", ignore_index=True)     # one row per job
losses["S"] += 60 * SET.get("shift_S", 0)
if "ended_within" in SET:
    losses = losses[losses.E - losses.S <= 60 * SET["ended_within"]].reset_index(drop=True)
losses["inc"] = jc.incidents(losses.S.values, W.incident_gap)
events = pd.read_parquet(DATA / f"{SYSTEM}_events.parquet")
events = events[(events.t >= t0) & (events.t < t1)].rename(columns={"t": "S"}).assign(a=np.nan)       # job: did it hit one
jobs = pd.read_parquet(DATA / f"{SYSTEM}_jobs.parquet")
alerts = {k: g for k, g in pd.read_parquet(DATA / f"{SYSTEM}_alerts.parquet").groupby("rule")}

INTERVAL = 60.0 * SET["hours"] if "hours" in SET else SET.get("factor", 1) * systems.interval(jobs, losses, cut, CHECKPOINT, t0)

first, last = losses[(losses.S >= t0) & (losses.S < cut)], losses[(losses.S >= cut) & (losses.S < t1)]
seen = {k: g[(g.t >= t0) & (g.t < cut)] for k, g in alerts.items()}
later = {k: g[(g.t >= cut) & (g.t < t1)] for k, g in alerts.items()}
rate = {k: jc.notifications(g.t.values, W) / ((cut - t0) / DAY) for k, g in seen.items()}
seen = {k: g for k, g in seen.items() if rate[k] <= max(BUDGETS)}
on_jobs = lambda g: g.loc[g.job >= 0, ["t", "job", "nodes"]]

pi = events.job.mean()
plain = jc.break_even(first, jobs[jobs.a < cut], CHECKPOINT, W)
worth = jc.break_even(first, jobs[jobs.a < cut], CHECKPOINT, W, safe_every=INTERVAL)
print(f"{SYSTEM}: jobs {len(losses)}, incidents {losses.inc.nunique()}, first part {first.inc.nunique()}, last part {last.inc.nunique()}")
print(f"share of events that hit a job {pi:.3f}, recall ratio needed {jc.recall_ratio_needed(pi):.2f}, break-even precision "
      f"{plain['precision']:.4f} without and {worth['precision']:.4f} with a checkpoint every {INTERVAL / 60:g} hours")

# event standard: events caught, job or not, against the 95% limit of random units
ev_first = events[events.S < cut]
ev = {}
for k, g in seen.items():
    hit, p = jc.caught(g, ev_first, units, W, need_job=False)
    ev[k] = dict(hits=int(hit.sum()), p=jc.core.poisson.sf(hit.sum() - 1, p.sum()) if hit.any() else 1.0)
ev = pd.DataFrame(ev).T

if ANY:
    table = jc.score(seen, first, units, W, checkpoint=CHECKPOINT, typical=worth["benefit"],
                     alert_jobs={k: on_jobs(g) for k, g in seen.items()}, interval=INTERVAL)
else:
    table = jc.score(seen, first, units, W, checkpoint=CHECKPOINT, typical=plain["benefit"],
                     spent={k: jc.actions(on_jobs(g), CHECKPOINT, W)[1] for k, g in seen.items()})


def outcome(rule):
    """Later part: incidents warned in time, the number expected from random units, node-hours saved and spent."""
    if rule is None:
        return dict(later=0, expected=0.0, saved=0.0, spent=0.0, checkpoints=0, alerts=0, notifications=0, days=(t1 - cut) / DAY)
    g = later[rule]
    e = jc.evidence(g, last, units, W, on_jobs(g) if ANY else None)
    if ANY:
        n, spent, saved = jc.bill(on_jobs(g), last, CHECKPOINT, INTERVAL, W)
        saved = saved.sum()
    else:
        n, spent = jc.actions(on_jobs(g), CHECKPOINT, W)
        saved = jc.saved_work(g, last, W, checkpoint=CHECKPOINT).sum() if len(g) else 0.0
    return dict(later=e["hits"], expected=e["expected"], saved=saved, spent=spent, checkpoints=n, alerts=len(g),
                notifications=jc.notifications(g.t.values, W), days=(t1 - cut) / DAY)


rows = []
for b in BUDGETS:
    fit = [k for k in seen if rate[k] <= b]
    e = ev.loc[fit]
    e = e[e.p < 0.05].sort_values("hits", ascending=False)
    t = table.loc[fit]
    picks = {"events": e.index[0] if len(e) else None, "jobs": jc.choose(t.drop(columns=TESTS), family=1)[0],
             "test 1": jc.choose(t.drop(columns=TESTS))[0], "tests 1 and 2": jc.choose(t)[0]}
    for s, k in picks.items():
        rows.append(dict(system=SYSTEM, budget=b, candidates=len(fit), standard=s, pick=k or "none",
                         hits=0 if k is None else int(table.hits[k]), **outcome(k)))
R = pd.DataFrame(rows)
print(R.round(2).to_string(index=False))
R.to_csv(OUT / f"{NAME}_choice.csv", index=False)

used, spent, lost = jc.schedule_cost(jobs[(jobs.a >= cut) & (jobs.a < t1)], last, CHECKPOINT, INTERVAL)
print(f"last part: checkpoints every {INTERVAL / 60:g} hours cost {100 * spent / used:.3f}% of the node-hours used, "
      f"failures still destroy {100 * lost / used:.3f}%")
verdict = jc.choose(table)[1]
print(verdict.verdict.value_counts().to_string())
print(verdict[verdict.hits > 0].sort_values("p").round(4).head(15).to_string())
verdict.to_csv(OUT / f"{NAME}_rules.csv")

# rules that pass only one of the two tests within the largest budget, and what they do later
one = verdict[verdict.gate1 != verdict.gate2]
one = one.join(pd.DataFrame({k: outcome(k) for k in one.index}).T.add_prefix("later_"))
print("only one test passed:", one.T.to_string() if len(one) else "none")
one.to_csv(OUT / f"{NAME}_one_test.csv")
