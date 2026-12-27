# Addendum T: does the failure history of a node say where the next loss will be?

Written 2026-12-26 05:39 PT, before it was computed. Known before: draining a unit for 24 hours after a loss avoided 1.0% to 2.3% of the later incidents (addendum R).

Reason: Ma et al., "Don't Predict, Prioritize" (KDD 2026, arXiv 2607.15115), report for a production GPU cluster that the time of a failure cannot be predicted from telemetry, but that a ranking of hosts by their failure history puts 64% of the failures of the next seven days into the top 5% of the hosts (AUROC 0.834; incumbent health score 21%). We ask whether this holds on the public HPC systems, where the losses that interrupt jobs can be told apart.

## Method
- Systems and units: Marconi100 (nodes), Mira (node boards), Theta (nodes), Stampede (nodes; only losses that hit a job are known).
- Every seven days all units are ranked by a score that uses only earlier losses: the number of losses, each weighted by exp(-age/tau). tau is chosen from 7, 30, 90, 365 days and infinity on the first 60% of the period (largest AUROC). Ties are broken at random (average over ties). No learned model.
- Outcomes in the last 40%: AUROC of the score for units that have a loss in the next seven days against all others, and the share of the losses that lie on the top 5% of the units (expected without information: 5%).
- Two sets of losses: all losses of a unit, and losses that interrupt a running job (first loss of an incident per job). Intervals from resampled incidents.
- Bound on the value: share of the lost node-hours (no checkpoints) of jobs whose failing unit was among the top 5% when the job started. A scheduler that keeps all jobs off these units, without any cost, could save at most this share.

## Expectations
- T1. For losses that interrupt jobs, the top 5% hold less than 30% of the losses on every system (far below 64%).
- T2. The AUROC is above 0.5 (interval excludes 0.5) on at least two systems and below 0.75 on all.
- T3. For all losses on Marconi100, which include idle nodes, the concentration is higher than for the losses that interrupt jobs.
- T4. The avoidable share of the lost node-hours is below 20% on every system.
