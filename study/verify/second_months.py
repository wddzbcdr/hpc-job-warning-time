"""Second program for the months of records that both tests need (Section 4.4), written from the rules in the paper. It uses neither the library nor the first program.

A period of M months has a Poisson number of incidents at the rate of the system per month with data. Each is drawn from the incidents that enter the tests. The predictor warns a share r of them 30 minutes
before the loss, once for every job of the incident that has run for longer, and raises (1 - p) / p false warnings per incident that it warns, at random times and each on one unit.
Test 1 (best of three candidates): the warned incidents against the number that the same warnings reach on random units, with one draw of the false warnings for every window.
Test 2: the lower limit of the saved node-hours against the node-hours of all checkpoints.
usage: second_months.py TABLES OUT.csv [PERIODS]"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2, poisson

T, OUT, PERIODS = sys.argv[1].rstrip("/") + "/", sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000
LENGTHS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 24, 30, 36, 48, 60, 84, 120]
MONTH = 365.25 / 12                                                                   # days
# memory per node (GB), nodes per link, link (GB/s), file system (GB/s), copies; best interval in hours (None: no periodic checkpoints)
SYSTEMS = dict(marconi100=(320, 1, 2, np.inf, 2, None), stampede=(32, 1, 1, 150, 1, 3), mira=(16, 128, 4, 240, 1, 8), theta=(208, 1, 1, 172, 1, 16))


def hours_to_write(n, memory, per_link, link, system, copies):                        # Equation (4) with 30% of the memory
    n = np.asarray(n, float)
    return copies * .3 * memory * n / np.minimum(link * np.ceil(n / per_link), system) / 3600


def lost_jobs(name):
    """one row for each lost job: incident, age at the loss (hours), nodes, share of the N units of test 1; and the days with data"""
    d = pd.read_parquet(f"{T}{name}_losses.parquet")
    if name == "marconi100":                                                          # the losses before which the failing node was scored, from the evidence block on
        days, units, d = len(pd.read_parquet(T + "marconi100_slots.parquet")) / 96, round(pd.read_parquet(T + "marconi100_blocks.parquet").units.mean()), d[(d.m > 0) & (d.block >= 152)]
    else:
        meta = json.load(open(f"{T}{name}_meta.json"))
        days, units = meta.get("days_with_data", (meta["t1"] - meta["t0"]) / 86400), meta["n_units"]
    d = d[d.a < d.S].sort_values(["S", "job"]).drop_duplicates("job").reset_index(drop=True)
    if "inc" not in d:
        d["inc"] = (d.S.diff() > 1800).cumsum()
    return pd.DataFrame(dict(inc=pd.factorize(d.inc)[0], age=(d.S - d.a) / 3600, n=d.nodes.astype(float), share=(d.units / units).clip(upper=.999))), days


rows = []
for name, (*store, every) in SYSTEMS.items():
    rng = np.random.default_rng([20261227, len(name)])
    d, days = lost_jobs(name)
    d["write"] = hours_to_write(d.n, *store)
    d["told"] = d.age > .5
    planned = every * np.floor(((d.age - d.write) / every).clip(lower=0)) if every else 0 * d.age              # the last scheduled checkpoint that was finished
    d["saved"] = np.where(d.told & (d.write <= .5), (d.age - .5 - planned).clip(lower=0), 0) * d.n
    d["spent"] = np.where(d.told, d.write * d.n, 0)
    d["window"] = (d.age - .25).clip(0, 1.25)                                         # hours of the useful window in which the job runs
    d = d.sort_values("inc", kind="stable").reset_index(drop=True)
    size = d.groupby("inc").size().values                                             # the jobs of incident i are the rows first[i] to first[i] + size[i]
    first, total = np.r_[0, np.cumsum(size)[:-1]], lambda c: np.bincount(d.inc, c)
    saved, spent, jobs_told = total(d.saved), total(d.spent), total(d.told)
    small, window = np.log1p(-d.share.values), d.window.values
    own = total(np.where(d.told, small, 0)) * jobs_told                               # log chance that the incident's own warnings miss all of its jobs when they fall on random units
    j = pd.read_parquet(f"{T}{name}_jobs.parquet", columns=["a", "e", "nodes"]).query("e > a and nodes > 0")
    false_cost = float(np.average(hours_to_write(j.nodes, *store) * j.nodes, weights=(j.e - j.a) * j.nodes))   # the checkpoint of a running job
    rate = len(size) / (days / MONTH)
    print(f"{name}: {len(d)} jobs, {len(size)} incidents, {rate:.2f} per month with data, a caught one saves {saved.mean():.0f} and costs {spent.mean():.1f} node-hours, a false warning costs {false_cost:.2f}; a job holds {d.share.mean():.3f} of the units", flush=True)

    def periods(M, r, per_hit, count):
        """which of `count` periods of M months pass test 1 and test 2"""
        n = rng.poisson(rate * M, count)
        of, i = np.repeat(np.arange(count), n), rng.integers(0, len(size), n.sum())
        hit = (rng.random(len(i)) < r) & (jobs_told[i] > 0)
        h = np.bincount(of, hit, count)
        false = h * per_hit
        miss = own[i] * hit
        row = np.repeat(np.arange(len(i)), size[i])                                   # every job of every incident of every period
        job = np.repeat(first[i] - np.r_[0, np.cumsum(size[i])[:-1]], size[i]) + np.arange(len(row))
        k = rng.poisson(false[of][row] / (M * MONTH * 24) * window[job])              # false warnings that fall into the window of this job
        miss += np.bincount(row, k * small[job], len(i))
        chance = np.bincount(of, -np.expm1(miss), count)
        y, v = np.bincount(of, saved[i] * hit, count), np.bincount(of, saved[i] ** 2 * hit, count)
        low, g = np.zeros(count), v > 0
        low[g] = v[g] / (2 * y[g]) * chi2.ppf(.05, 2 * y[g] ** 2 / v[g])
        spend = np.bincount(of, spent[i] * hit, count) + false * false_cost
        return (h > 0) & (poisson.sf(h - 1, chance) < .05 / 3), (h > 0) & (low > spend)

    for r in (.05, .1, .2, .4):
        for p in (.5, .1, .05, .02):
            per_hit, found = round((1 - p) / p), {}
            for M in LENGTHS:
                one, two = np.concatenate([periods(M, r, per_hit, 100) for _ in range(PERIODS // 100)], 1)
                for key, ok in (("test1", one), ("test2", two), ("both", one & two)):
                    if key not in found and ok.mean() >= .8:
                        found[key] = M
                if len(found) == 3:
                    break
            rows.append(dict(system=name, recall=r, precision=p, **{key: found.get(key, np.nan) for key in ("test1", "test2", "both")}))
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string())
