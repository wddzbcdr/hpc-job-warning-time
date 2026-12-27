# jobclock

Evaluate node-failure warnings on the clock of the running job. The package needs only tables of times: losses, warnings and jobs. It does not train anything.

Version 0.4.1. Requirements: Python 3.10 or later, numpy, pandas, scipy (`pip install .`). Run the tests with `python3 -m pytest -q tests` (43 tests).

## Input

All times are seconds on one common axis. A unit is whatever a loss and a warning are located on (node, blade, node board), numbered from 0.

| Table | Columns |
| --- | --- |
| losses | `S` time the unit was lost, `unit`, `a` start of the job that ran there (NaN if idle), `nodes` of that job; optional `job`, `units` (units of the job on which a warning can appear), `E` recorded end, `L` label, `inc` incident number |
| alerts | `t` time, `unit` |
| jobs | `a` start, `e` end, `nodes`; also `job` and `unit`, one row per job and unit, for `jobs_at` and `who_when` |
| scores | `t`, `unit`, `score`, for `who_when` only |

`jobs_at(alerts, jobs)` adds the jobs that run on the warned units. Its result (`t`, `job`, `nodes`) is the `alert_jobs` table of the functions below.

## Order of use

1. `clocks(losses)`: how late the recorded end and the label are. Continue only if the error of `S` is smaller than the lead you require.
2. `ceiling(losses)`: share of incidents whose jobs had run long enough to be warned.
3. `job_share(event_t, event_unit, losses)`: share of all recorded events that hit a running job. `recall_ratio_needed` turns it into the advantage a job-protecting predictor needs under event counting.
4. `checkpoint_minutes(...)`, `best_interval(jobs, losses, checkpoint)`: what a checkpoint costs, and the best interval without any predictor. Choose both on earlier data.
5. `score(candidates, losses, n_units, checkpoint=..., alert_jobs=..., interval=...)` and `choose(table)`: the candidate to deploy, or none. Test 1 asks whether it warns more incidents than chance, corrected for the number of candidates. Test 2 asks whether the work that it saves on top of the interval exceeds the cost of all checkpoints it triggers. Every candidate gets a verdict: `deploy`, `not proven` or `not worth it`.
6. `who_when(scores, losses, healthy)`: does a score know which job is at risk, or when its unit will be lost? The signal in time is `when - same_age`. `when` alone can look like a forecast although the job has only become older.
7. Check the decision itself with `synthetic` (a predictor of known quality) and `shifted` (the same alerts at unrelated times).

If the loss times may be late by up to g minutes, use `Window(guard=g)`. Otherwise a rule that reacts to failures can pass test 2.

## Example

```python
import numpy as np, pandas as pd, jobclock as jc

rng, hour, stop = np.random.default_rng(0), 3600.0, 365 * 86400.0
ends = [np.cumsum(rng.uniform(6, 30, 600)) * hour for _ in range(1000)]                     # one job after another on 1,000 units
jobs = pd.concat([pd.DataFrame(dict(unit=u, a=x[:-1], e=x[1:], nodes=16)) for u, x in enumerate(ends)], ignore_index=True)
jobs = jobs[jobs.e < stop].reset_index(drop=True).rename_axis("job").reset_index()
lost = jobs.sample(200, random_state=0)
losses = lost.assign(S=lost.a + rng.random(200) * (lost.e - lost.a), units=1)[["S", "unit", "a", "nodes", "job", "units"]]

checkpoint = jc.checkpoint_minutes(memory_gb=256, node_gbps=1, system_gbps=100)
interval = jc.best_interval(jobs, losses, checkpoint)
candidates = {
    "good": jc.synthetic(losses, recall=0.4, precision=0.5, n_units=1000, start=0, stop=stop, rng=rng),
    "noise": pd.DataFrame(dict(t=rng.uniform(0, stop, 400), unit=rng.integers(0, 1000, 400))),
}
alert_jobs = {k: jc.jobs_at(v, jobs) for k, v in candidates.items()}
pick, table = jc.choose(jc.score(candidates, losses, 1000, checkpoint=checkpoint, alert_jobs=alert_jobs, interval=interval))
print(pick)                                     # good
print(table[["hits", "expected", "p", "saved", "saved_low", "spent", "verdict"]].round(3))
```

## The paper's selections

The programs in `examples/` need only the prepared tables in `data/tables` and this package.

| Command | System |
| --- | --- |
| `python3 examples/alcf.py mira DATA OUT` (also `theta`, `intrepid`) | Mira, Theta, Intrepid |
| `python3 examples/m100.py DATA OUT` | Marconi100 |
| `python3 examples/stampede.py DATA OUT` | Stampede |

A last argument in JSON changes the settings, for example `'{"name":"never","hours":Infinity}'` for jobs that write no periodic checkpoints. The keys are listed in `examples/alcf.py`.

## Assumptions to know

- Losses closer than 30 minutes form one incident. Confidence limits resample or count incidents, not jobs.
- A warning triggers one checkpoint of each job on the unit, at most one per job and hour. The duration is a lower bound, because one job gets the whole file system.
- Work saved is counted from the last periodic checkpoint that was finished in time, or from the start of the job if there is none. It is not a saving if the restarted job fails again.
- Test 1 compares with random units at the same times. Passing it says that a warning knows *which* unit is at risk, not *when*. Use `who_when` for that. It also gives no credit to warnings that announce a failure of the whole machine without naming the right units. To see whether the times of the warnings carry information, compare the bill with that of `shifted` warnings.
- The probability of test 1 is a Poisson approximation. If few candidates come close to the limit, check them by drawing random units again, with the times of the warnings kept.
