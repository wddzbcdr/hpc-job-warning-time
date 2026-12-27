# Evaluation method

## Input tables

Each file is UTF-8 CSV with a header in the order below. Express all times as nonnegative integer seconds relative to one origin. Sort order is immaterial. A unit is a warning target, such as a node or a board. Use the same unit type throughout a run.

| File | Header | Meaning |
| --- | --- | --- |
| [jobs.csv](../examples/demo/jobs.csv) | `job_id,start_s,end_s,units,nodes,checkpoint_s` | Unique run ID, start, recorded end, unit IDs joined with a vertical bar, physical node count and duration of one recoverable write in seconds |
| [losses.csv](../examples/demo/losses.csv) | `job_id,incident_id,loss_s,label_s` | One row per interrupted job. Use the same incident ID for related losses. Leave the final field empty if there is no label clock |
| [warnings.csv](../examples/demo/warnings.csv) | `time_s,unit` | One row per distinct raw signal and target unit |

Use one stable allocation per job. Unit names and IDs are opaque strings without leading or trailing whitespace. Each job has at least one unit, positive duration, positive node count and positive checkpoint time. Only the loss and warning tables may have zero data rows. Supply a positive machine size with `--units`, including idle units. The ID set can be smaller than the machine.

Inputs are normalized upstream. The evaluator does not infer loss times from exit codes, group failures, train models or select thresholds. A known late loss estimate should be handled by sensitivity analysis.

## Two different questions

### Nominal warning

For each available reference time R, a hypothetical warning arrives at R − L. The nominal lead L is `--nominal-lead-s` (default 900). If S is the estimated loss time, then

```text
delay          = R − S
effective lead = L − delay
```

A negative lead puts the warning after the estimated loss. A job can finish a checkpoint if the warning arrives during its recorded allocation [start, end) and the write plus the guard finishes by S. For each clock, count an incident once if any affected job qualifies. The denominator includes only incidents with at least one observed value for that clock. Compare denominators before comparing clocks.

### Observed warnings

Accept the first signal on each unit. Accept its next signal at least 3,600 seconds later. A suppressed signal does not restart the timer. Group emitted warnings into machine-wide notifications using the same rule, anchored at the first warning of each group. Notification grouping preserves all emitted unit warnings for scoring.

A warning on **any** allocated unit is timely if the job is running and its time t satisfies

```text
900 ≤ S − t ≤ 5,400
```

The window is fixed even when the nominal lead changes. Count a hit once per incident. Losses dated before job start remain in the denominator and cannot earn a hit.

## Random placement

Keep every emitted timestamp, including repeated timestamps on distinct units. For one incident and time t, let U(t) be the union of the units allocated to affected jobs whose timely windows include t. With N machine units, each independent uniform draw misses with probability 1 − |U(t)| / N.

Multiply the miss probabilities across emitted warnings and subtract the result from one. Sum those hit probabilities over incidents to get `expected_uniform`. For example, three eligible draws on a six-unit machine with three eligible units give 1 − (1 − 3/6)³ = 0.875. The implementation handles overlapping allocations by counting each eligible unit once per draw. It uses log probabilities for numerical stability.

The random placement model permits repeated draws on the same unit. It does not reapply the quiet period, restrict draws to busy units, or provide a significance test.

## Extra checkpoint accounting

Every emitted warning triggers an extra write on each running job on its unit, subject to a separate 3,600-second quiet period per job. Exposure ends at the earlier of the recorded end and estimated loss. Count the full cost of each triggered write, including writes on healthy jobs and writes that finish too late.

For a job with n physical nodes, write duration C and completion guard g, a snapshot begun at t can earn credit when t + C + g ≤ S. The guard defaults to zero. Snapshots preserve progress as of their start. A supplied baseline interval P schedules snapshots at start + kP for positive integer k. Set P to zero to disable periodic writes. The same completion rule applies to both kinds of write.

Let B be the start of the last eligible periodic snapshot, or the job start if there is none. Let A be the start of the last eligible extra snapshot. Count the benefit at most once for each interrupted job.

| Quantity | Node-seconds |
| --- | --- |
| Extra cost per write | n × C |
| Benefit per interrupted job | n × max(0, A − B), or zero if there is no A |
| Net benefit | Sum of benefits minus sum of extra costs |

A warning outside the timely window can still save work. Conversely, a timely warning can fail to leave enough time for a write. The calculation assumes a fixed write duration and ignores contention and restart overhead. Results are descriptive point estimates for a specified baseline. They do not establish statistical confidence or justify deploying a predictor.
