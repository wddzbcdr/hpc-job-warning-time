# Addendum U: the final version of the two tests on a system whose outcomes have not been looked at (Intrepid)

Written 2026-12-26 05:56 PT, before any event was related to the end of any job.

Reason: the present version of the two tests was fixed after results on the four main systems were known (addenda P, Q). Intrepid is the only public system in our hands with hardware events, jobs and tasks that has not been analysed. It serves as a confirmation of the final version. Nothing in the tests is changed for it.

## What has been seen
Field names and first rows; counts of events by severity, category, control action, message and month; number of tasks that carry a fatal event, by category (67 tasks in 66 incidents for the hardware categories, 162 tasks for all); the names and sizes of the partitions. Not seen: when tasks or jobs ended relative to any event, exit codes, how long jobs had been running, any rule or score.

## Data
Intrepid, IBM Blue Gene/P, 40 racks, 40,960 nodes, 1,280 node cards of 32 nodes. Event log 2012-11-01 to 2014-01-17 (severity ERROR and FATAL only), job table, task table (until 2013-12-31). Period: 2012-11-01 to 2013-12-31. The first 60% selects, the last 40% is scored once.

## Definitions (as on Mira, addendum C, where the data allow)
1. Time zone: the shift among 0, +-1, +-5, +-6 hours with the largest share of events with a task number inside the run of that task. Fixed afterwards.
2. Loss S: the first FATAL event of a hardware category that carries the number of a task and lies inside the run of the task. Hardware: _bgp_unit_ddr, _ppc450, _collective, _snoop, _l3, _torus, _dma, _serdes, bg_subcomp_e10000, PALOMINO*, BPC_CHIP, BPL_CHIP. Not hardware: _bgp_unit_kernel, _bgp_unit_cns, _bgp_unit_ciod, bg_subcomp_linux. Unlike Mira, the log has no control action END_JOB, so it does not say that the event ended the task. We report how often the task ended within 10 minutes and do not filter by it. No exit code is used.
3. E: end of the job in the job table (task end as a secondary result). Incidents: losses at most 30 minutes apart.
4. Unit: node card. A warning counts on any node card of the partition of the job (final version of the tests). A loss whose event names a link card has no node card of its own; it still counts for the job.
5. Counted events (event standard): FATAL events that name a node card, first after 24 quiet hours on that card, with or without a job.
6. Candidates: "ERROR message M at least c times on the node card within 60 minutes", c = 1, 3, 10, 30; only messages of the first 60%; silent for 60 minutes after a warning. No learned models.
7. Checkpoint: 30% of 2 GB per node, one 1.25 GB/s link for 64 nodes, file system 84 GB/s (Carns et al. 2011: one 10 Gb/s link per I/O node with 64 compute nodes, 78 GiB/s peak). Reference: best single interval on the first 60%, same grid as before.
8. Everything else as in the paper: window 15 to 90 minutes, notifications merged within 60 minutes, budgets 0.1 to 5 per day, guard 0, positive control (precision 0.5, recall 0.1 to 0.8, 200 repetitions per cell, budgets 0.1 to 1), 1,000 time shifts.

Condition from addendum F: at least 50 interrupted jobs in 30 incidents. Otherwise description only.

## Expectations
- U1. Median of E - S by incident below 2 minutes (control system notices, as on Mira).
- U2. 60% to 90% of the incidents hit a job that had run for 15 minutes.
- U3. Less than 25% of the counted events hit a running job (Mira 2.3%; Zheng et al. 2010 report 21.6% for one month of 2008 on this machine, after filtering).
- U4. In the 15 to 90 minutes before the loss, the failing node card shows an ERROR event less than 10 percentage points more often than at other times of the same job.
- U5. Both tests deploy nothing at all six budgets.
- U6. At the budgets where the event standard or the job standard deploys something, they choose different rules in at least half; what the event standard deploys warns no more later incidents than the 95% limit of random units.
- U7. Positive control: both tests select the useful predictor in at least 90% of the trials at recall 0.4 and in at most 80% at recall 0.1 (few incidents), and the useless one never. Event counting selects the useless one more often than the useful one at recall 0.4.
- U8. Both tests deploy a time-shifted copy of the real warnings in at most 1% of the trials.
- U9. An operator who deploys by point estimate (addendum S) deploys a rule at three budgets or more, and it costs more than it saves later.
- U10. A perfect warning 15 minutes before the loss leaves time for one checkpoint in 55% to 85% of the incidents.

## Secondary (not predictions)
Losses without _bgp_err_collective_lcl_fifos_not_empty (it may be a message of the clean-up after a job); only tasks that ended within 60 minutes after the event; losses that also include FATAL events of the I/O nodes (_bgp_unit_ciod, bg_code_panic).
