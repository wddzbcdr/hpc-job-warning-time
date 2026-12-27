"""How many months of records does it take to show that a warning is worth deploying, with the final tests? Simulation from the real incidents.

A predictor with recall r and precision q warns 30 minutes ahead on a unit of every job of an incident that runs by then. A caught incident
brings the work that these jobs would have lost beyond the last scheduled checkpoint (best single interval) and costs one checkpoint of each. There
are (1 - q) / q false warnings per caught incident, each at the cost of one checkpoint of a job drawn by node-hours. Test 1: Poisson against
random units, any unit of the job counts, 0.05/3. The warnings of a caught incident lie in its own window, so random units may hit it as well
(addendum AG; before, all warnings were spread over the period). Test 2: the gamma lower limit of the savings must exceed the cost. The result
is the first of the lengths in MONTHS at which 80% of the simulated periods pass.
Every system has its own random numbers, so that a change of one system leaves the others as they are.
usage: v7_months.py [0]      0: jobs write no periodic checkpoints. Set PROCESSES to run the systems side by side."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from settings import *
import jobclock as jc

NO_SCHEDULE = sys.argv[1:2] == ["0"]
LEAD, DRAWS = 30., 2000
MONTHS = (1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24, 30, 36, 48, 60, 84, 120)
SYSTEMS = ("marconi100", "stampede", "mira", "theta")


def incidents_of(system):
    """per incident: node-hours that a caught incident saves, node-hours of its checkpoints, log chance that its own warnings on random units miss
    it, the same for one stray warning per hour, any job old enough; and for the system: incidents per month with data (addendum AE), node-hours
    of a false warning"""
    checkpoint, best = cost(system), hours(system)
    jobs = pd.read_parquet(f"{TABLES}{system}_jobs.parquet")
    jobs = jobs[(jobs.e > jobs.a) & (jobs.nodes > 0)]
    lost = pd.read_parquet(f"{TABLES}{system}_losses.parquet")
    if system == "marconi100":
        blocks = pd.read_parquet(f"{TABLES}marconi100_blocks.parquet")
        first, days, units = blocks.start.iloc[0], blocks.days.sum(), int(round(blocks.units.mean()))
        lost = lost[(lost.m > 0) & (lost.S >= first)]
    else:
        meta = json.load(open(f"{TABLES}{system}_meta.json"))
        days, units = meta.get("days_with_data", (meta["t1"] - meta["t0"]) / 86400), int(meta["n_units"])
    lost = lost[lost.S > lost.a].sort_values("S").drop_duplicates("job")
    inc = lost.inc.values if "inc" in lost else jc.incidents(lost.S.values)
    nodes, run = lost.nodes.values.astype(float), (lost.S - lost.a).values / 60
    minutes = np.asarray(checkpoint(nodes), float)
    interval = 1e12 if NO_SCHEDULE or not np.isfinite(best) else best * 60.
    kept = np.floor(np.maximum(run - minutes, 0) / interval) * interval                  # what the last scheduled checkpoint keeps
    helped = (run > LEAD) & (minutes <= LEAD)
    by_incident = lambda x: pd.Series(x).groupby(inc).sum().values
    saved = by_incident(nodes * np.where(helped, np.maximum(run - LEAD - kept, 0), 0) / 60)
    paid = by_incident(np.where(run > LEAD, nodes * minutes / 60, 0))
    log_miss = np.log1p(-np.minimum(lost.units.values / units, .999))
    own = by_incident(np.where(run > LEAD, log_miss, 0)) * by_incident((run > LEAD).astype(float))         # one warning for each running job
    stray = by_incident(log_miss * np.clip(run - 15, 0, 75) / 60)                        # hours of the window in which the job runs
    old = pd.Series(run > LEAD).groupby(inc).any().values
    size = jobs.nodes.values.astype(float)
    work = size * (jobs.e - jobs.a).values
    false = (np.asarray(checkpoint(size), float) / 60 * size * work).sum() / work.sum()
    return saved, paid, own, stray, old, len(saved) / (days / 30.4), false


def months(system):
    rng = np.random.default_rng([7, SYSTEMS.index(system)])
    saved, paid, own, stray, old, rate, false = incidents_of(system)
    rows = []
    for recall in (.05, .1, .2, .4):
        for precision in (.5, .1, .05, .02):
            got = [None, None, None]
            for m in MONTHS:
                passed = np.zeros((DRAWS, 3), bool)
                for i in range(DRAWS):
                    every = rng.integers(0, len(saved), rng.poisson(rate * m))           # the incidents of the period
                    caught = (rng.random(len(every)) < recall) & old[every]              # those that the predictor catches while a job runs
                    k = every[caught]
                    hits = len(k)
                    if not hits:
                        continue
                    wrong = hits / precision - hits
                    expected = (1 - np.exp(own[every] * caught + stray[every] * wrong / (m * 30.4 * 24))).sum()
                    passed[i, 0] = poisson.sf(hits - 1, expected) < .05 / 3
                    passed[i, 1] = jc.gamma_lower(saved[k]) > paid[k].sum() + wrong * false
                    passed[i, 2] = passed[i, 0] and passed[i, 1]
                for j in range(3):
                    if got[j] is None and passed[:, j].mean() >= .8:
                        got[j] = m
                if None not in got:
                    break
            rows.append(dict(system=system, recall=recall, precision=precision, test1=got[0], test2=got[1], both=got[2]))
    print(f"{system}: {rate:.2f} incidents per month; a caught one saves {saved.mean():.0f} node-hours (median {np.median(saved):.0f}) and costs {paid.mean():.0f}, a false warning costs {false:.2f}", flush=True)
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("PROCESSES", 1))) as pool:
        table = pd.DataFrame(sum(pool.map(months, SYSTEMS), []))
    table.to_csv(OUT + f"value/v7_months{'_none' if NO_SCHEDULE else ''}.csv", index=False)
    for c in ("both", "test1"):
        print(c)
        print(table.pivot_table(index=["system", "recall"], columns="precision", values=c, aggfunc="first", dropna=False, sort=False).to_string())
