"""Evaluate warnings against allocations and incident-labelled loss estimates."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
from math import expm1, fsum, log1p
from typing import Iterable

from .model import Job, Loss, Policy, Warning

MIN_LEAD = 15 * 60
MAX_LEAD = 90 * 60
QUIET = 60 * 60


def _spaced(times):
    """Anchor the quiet period at the last accepted timestamp."""
    last = None
    for t in times:
        if last is None or t - last >= QUIET:
            last = t
            yield t


def _window(job: Job, loss: Loss) -> tuple[int, int]:
    # Integer seconds, inclusive bounds. The recorded end is exclusive.
    return max(job.start_s, loss.loss_s - MAX_LEAD), min(
        job.end_s - 1, loss.loss_s - MIN_LEAD
    )


def _chance(members, times: list[int], n: int) -> float:
    """Probability that at least one job in this incident is warned.

    Sweep changes in the union of eligible units. A single draw can cover
    multiple jobs, so multiplying separate per-job miss rates would be wrong.
    """
    changes = defaultdict(Counter)
    for job, loss in members:
        lo, hi = _window(job, loss)
        if lo <= hi:
            changes[lo].update(job.units)
            changes[hi + 1].subtract(job.units)

    active = Counter()
    previous = 0
    log_miss = 0.0
    for t, delta in sorted(changes.items()):
        until = bisect_left(times, t)
        if active and until > previous:
            if len(active) == n:
                return 1.0
            log_miss += (until - previous) * log1p(-len(active) / n)
        active += delta  # Counter discards counts that return to zero.
        previous = until
    return -expm1(log_miss) if log_miss else 0.0


def _clock_rows(job: Job, loss: Loss, policy: Policy):
    """Counterfactual warning at a fixed lead before each available record."""
    rows = {}
    for clock, anchor in (("loss", loss.loss_s), ("end", job.end_s), ("label", loss.label_s)):
        if anchor is None:
            continue
        t = anchor - policy.nominal_lead_s
        rows[clock] = {
            "delay_s": anchor - loss.loss_s,
            "effective_lead_s": loss.loss_s - t,
            "can_finish": (
                job.start_s <= t < job.end_s
                and t + job.checkpoint_s + policy.guard_s <= loss.loss_s
            ),
        }
    return rows


def _saved(job: Job, loss: Loss, actions: list[int], policy: Policy) -> int:
    """Incremental progress in node-seconds, counted once per interrupted job."""
    latest_start = loss.loss_s - policy.guard_s - job.checkpoint_s
    eligible = bisect_right(actions, latest_start)
    if not eligible:
        return 0
    baseline = job.start_s
    if policy.interval_s:
        baseline += ((latest_start - job.start_s) // policy.interval_s) * policy.interval_s
    return job.nodes * max(0, actions[eligible - 1] - baseline)


def evaluate(
    jobs: Iterable[Job],
    losses: Iterable[Loss],
    warnings: Iterable[Warning],
    policy: Policy,
) -> dict:
    """Return observed warning coverage, clock diagnostics and checkpoint costs."""
    by_job = {}
    units = set()
    for job in jobs:
        if job.job_id in by_job:
            raise ValueError(f"duplicate job {job.job_id}")
        by_job[job.job_id] = job
        units.update(job.units)
    if not by_job:
        raise ValueError("at least one job is required")

    lost = {}
    incidents = defaultdict(list)
    for loss in losses:
        if loss.job_id not in by_job:
            raise ValueError(f"unknown job {loss.job_id} in losses")
        if loss.job_id in lost:
            raise ValueError(f"repeated loss for job {loss.job_id}")
        lost[loss.job_id] = loss
        incidents[loss.incident_id].append((by_job[loss.job_id], loss))

    raw = sorted(warnings)
    by_unit = defaultdict(list)
    emitted = []
    previous = None
    for warning in raw:
        if warning == previous:
            raise ValueError(f"duplicate warning {warning}")
        previous = warning
        units.add(warning.unit)
        history = by_unit[warning.unit]
        if not history or warning.time_s - history[-1] >= QUIET:
            history.append(warning.time_s)
            emitted.append(warning.time_s)
    if len(units) > policy.unit_count:
        raise ValueError("unit_count is smaller than the number of observed units")

    rows = []
    hits = set()
    eligible = defaultdict(set)
    reachable = defaultdict(set)
    spent = saved = writes = 0
    for key, job in sorted(by_job.items()):
        loss = lost.get(key)
        stop = min(job.end_s, loss.loss_s) if loss else job.end_s
        triggers = []
        for unit in job.units:
            times = by_unit.get(unit, ())
            triggers.extend(times[bisect_left(times, job.start_s):bisect_left(times, stop)])
        actions = list(_spaced(sorted(triggers)))
        writes += len(actions)
        spent += len(actions) * job.nodes * job.checkpoint_s
        if loss is None:
            continue

        # The warning test uses unit warnings, even if a recent checkpoint
        # suppresses a second write on this job.
        lo, hi = _window(job, loss)
        timely = any(lo <= t <= hi for t in triggers)
        if timely:
            hits.add(loss.incident_id)
        progress = _saved(job, loss, actions, policy)
        saved += progress
        clocks = _clock_rows(job, loss, policy)
        for clock, row in clocks.items():
            eligible[clock].add(loss.incident_id)
            if row["can_finish"]:
                reachable[clock].add(loss.incident_id)
        rows.append({
            "job_id": key, "incident_id": loss.incident_id,
            "timely_warning": timely, "writes": len(actions),
            "saved_node_seconds": progress, "clocks": clocks,
        })

    expected = fsum(_chance(group, emitted, policy.unit_count) for group in incidents.values())
    return {
        "policy": asdict(policy),
        "jobs": len(by_job),
        "warnings": {
            "raw": len(raw),
            "emitted": len(emitted),
            "notifications": sum(1 for _ in _spaced(emitted)),
        },
        "incidents": {
            "total": len(incidents),
            "warned": len(hits),
            "expected_uniform": expected,
        },
        "nominal_warning": {
            clock: {"can_finish": len(reachable[clock]), "eligible": len(eligible[clock])}
            for clock in ("loss", "end", "label")
        },
        "checkpoints": {
            "extra_writes": writes,
            "spent_node_seconds": spent,
            "saved_node_seconds": saved,
            "net_node_seconds": saved - spent,
        },
        "interrupted_jobs": rows,
    }
