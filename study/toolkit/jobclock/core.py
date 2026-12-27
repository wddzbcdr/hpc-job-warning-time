"""Evaluate node-failure warnings on the clock of the running job.

Three clocks describe one failure of a node that runs a job:

  S  loss time: the last sign of life of the node (heartbeat, power reading, fatal hardware event)
  E  the end of the job as the scheduler recorded it
  L  the label: the first monitoring snapshot that shows the node as bad

A warning helps the job only if it comes before S, while the job runs, and early enough for one checkpoint.
All times are seconds on one common time axis. A *unit* is whatever a warning and a loss are located on
(node, node board); units are integers 0..n_units-1.

Tables
------
losses : DataFrame with columns
    S      loss time
    unit   failing unit
    a      start of the job that was running there (NaN if the unit was idle)
    nodes  nodes held by that job
    E, L   optional, recorded end and label time
    inc    optional, incident number (see ``incidents``)
alerts : DataFrame with columns t (time) and unit
jobs   : DataFrame with columns a (start), e (end), nodes; for ``jobs_at`` also job and unit (one row per job and unit)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2, poisson

HOUR = 3600.0


@dataclass(frozen=True)
class Window:
    """A warning counts if it comes ``early`` to ``late`` minutes before the loss."""
    early: float = 90.0
    late: float = 15.0
    incident_gap: float = 30.0   # losses closer than this belong to one incident
    merge: float = 60.0          # alerts of the whole machine within this time are one notification
    repeat: float = 60.0         # a unit stays silent for this long after an alert
    guard: float = 0.0           # ``bill`` credits only checkpoints finished this long before the loss: set it to the
                                 # largest delay of the recorded loss times that cannot be excluded


# ------------------------------------------------------------------ incidents, clocks, opportunity

def incidents(t, gap=30.0):
    """Number the incidents: sorted times whose gaps are at most ``gap`` minutes form one incident."""
    t = np.asarray(t, float)
    order = np.argsort(t, kind="stable")
    out = np.empty(len(t), int)
    out[order] = np.concatenate([[0], np.cumsum(np.diff(t[order]) > gap * 60)]) if len(t) else []
    return out


def _with_incidents(losses, w):
    if "inc" in losses:
        return losses
    return losses.assign(inc=incidents(losses.S.values, w.incident_gap))


def bootstrap_by_group(groups, stat, n=2000, seed=0, level=0.95):
    """Percentile interval of ``stat(row_positions)`` when whole groups (incidents) are resampled."""
    rng = np.random.default_rng(seed)
    codes = pd.factorize(np.asarray(groups))[0]
    order = np.argsort(codes, kind="stable")
    cuts = np.searchsorted(codes[order], np.arange(codes.max() + 2))
    rows = [order[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    v = [stat(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])) for _ in range(n)]
    return tuple(np.nanquantile(v, [(1 - level) / 2, (1 + level) / 2]))


def clocks(losses, w=Window(), n=2000, seed=0):
    """Median minutes between the clocks, one value per incident, with intervals from resampled incidents."""
    d = _with_incidents(losses, w)
    out = []
    for name, x, y in (("S to E", "S", "E"), ("E to L", "E", "L"), ("S to L", "S", "L")):
        if x not in d or y not in d:
            continue
        g = ((d[y] - d[x]) / 60).groupby(d.inc).median().dropna()
        if not len(g):
            continue
        v = g.values
        lo, hi = bootstrap_by_group(np.arange(len(v)), lambda i: np.median(v[i]), n, seed)
        out.append(dict(interval=name, incidents=len(v), median=np.median(v), lo=lo, hi=hi,
                        q10=np.quantile(v, .1), q90=np.quantile(v, .9)))
    return pd.DataFrame(out)


def ceiling(losses, leads=(5, 15, 30, 60), w=Window(), checkpoint=None, seed=0):
    """What a perfect warning X minutes before the loss could reach.

    incidents : share of incidents in which the job had already run for X minutes (mean over the jobs of an incident)
    work      : share of the lost node-hours that is saved
    ``checkpoint`` maps nodes -> minutes for one checkpoint; a warning only counts if the checkpoint fits into X.
    """
    d = _with_incidents(losses[losses.a.notna()], w)
    run = ((d.S - d.a) / 60).clip(lower=0).values
    n = d.nodes.values.astype(float)
    need = np.zeros(len(d)) if checkpoint is None else np.asarray(checkpoint(n), float)
    total = (n * run).sum()
    out = []
    for x in leads:
        ok = (run >= x) & (need <= x)
        share = pd.Series(ok).groupby(d.inc.values).mean().values
        lo, hi = bootstrap_by_group(np.arange(len(share)), lambda i: share[i].mean(), seed=seed)
        out.append(dict(lead=x, jobs=ok.mean(), incidents=share.mean(), lo=lo, hi=hi,
                        work=(n * np.where(ok, run - x, 0)).sum() / total))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ which job, or when

def who_when(scores, losses, healthy, w=Window(), baseline=(3.0, 24.0), controls=20, size=2.0, seed=0):
    """Does a score know which job is at risk, or when its node will be lost?

    scores  : DataFrame with columns t, unit, score (higher means more risk); all units with a job share the times t
    losses  : as above
    healthy : one row per job and unit that did not fail: unit, a, e, nodes

    who      : share of the other units with a lower score at the same time, ``early`` to ``late`` minutes before the loss
    when     : share of the scores of the same job on the same unit, ``baseline`` hours before the loss, that are lower
    same_age : ``when`` for up to ``controls`` healthy jobs whose size differs by at most the factor ``size`` and that ran
               at least as long, with a pretended loss at the same age
    Ties count half, 0.5 means no information. Scores drift as jobs get older, so the signal in time is when - same_age;
    ``when`` alone proves nothing. Returns one row per loss, and the means over incidents with 95% intervals.
    """
    rng = np.random.default_rng(seed)
    d = _with_incidents(losses[losses.a.notna()], w).reset_index(drop=True)
    by_unit = scores.sort_values(["unit", "t"], kind="stable")
    u, t, x = by_unit.unit.values, by_unit.t.values.astype(float), by_unit.score.values.astype(float)
    units, first = np.unique(u, return_index=True)
    ends = dict(zip(units, zip(first, np.append(first[1:], len(u)))))
    order = np.argsort(scores.t.values, kind="stable")
    all_t, all_u, all_x = scores.t.values[order], scores.unit.values[order], scores.score.values[order].astype(float)

    def lower(value, others):
        others = others[np.isfinite(others)]
        return np.nan if not len(others) else (others < value).mean() + 0.5 * (others == value).mean()

    def rows(unit, a, S):
        """Positions of the scores in the warning window and in the baseline of one job on one unit."""
        i, j = ends.get(unit, (0, 0))
        inside = lambda lo, hi: np.arange(i + np.searchsorted(t[i:j], max(lo, a)), i + np.searchsorted(t[i:j], hi, "right"))
        return inside(S - w.early * 60, S - w.late * 60), inside(S - baseline[1] * HOUR, S - baseline[0] * HOUR)

    def rise(unit, a, S):
        k, base = rows(unit, a, S)
        k = k[np.isfinite(x[k])]
        return np.mean([lower(v, x[base]) for v in x[k]]) if len(k) and np.isfinite(x[base]).sum() >= 2 else np.nan

    h = healthy.assign(run=healthy.e - healthy.a).sort_values("nodes", kind="stable")
    hn, hr, hu, ha = h.nodes.values, h.run.values, h.unit.values, h.a.values
    out = []
    for r in d.itertuples():
        who = []
        for k in rows(r.unit, r.a, r.S)[0]:
            i, j = np.searchsorted(all_t, t[k]), np.searchsorted(all_t, t[k], "right")
            who.append(lower(x[k], all_x[i:j][all_u[i:j] != r.unit]) if np.isfinite(x[k]) else np.nan)
        near = np.arange(np.searchsorted(hn, r.nodes / size), np.searchsorted(hn, r.nodes * size, "right"))
        near = near[hr[near] >= r.S - r.a]
        near = rng.permutation(near)[:controls]
        age = [rise(hu[q], ha[q], ha[q] + r.S - r.a) for q in near]
        out.append(dict(inc=r.inc, who=np.nanmean(who) if np.isfinite(who).any() else np.nan, when=rise(r.unit, r.a, r.S),
                        same_age=np.nanmean(age) if np.isfinite(age).any() else np.nan))
    out = pd.DataFrame(out, index=d.index)
    out["signal"] = out.when - out.same_age
    summary = []
    for name in ("who", "when", "same_age", "signal"):
        g = out.loc[out.signal.notna() if name != "who" else out.who.notna()].groupby("inc")[name].mean().values
        lo, hi = bootstrap_by_group(np.arange(len(g)), lambda i: g[i].mean(), seed=seed) if len(g) else (np.nan, np.nan)
        summary.append(dict(value=name, incidents=len(g), mean=g.mean() if len(g) else np.nan, lo=lo, hi=hi))
    return out, pd.DataFrame(summary).set_index("value")


# ------------------------------------------------------------------ what event counting rewards

def job_share(event_t, event_unit, losses, tolerance=60.0):
    """pi: share of the events used for evaluation that hit a running job.

    An event hits a job if a loss with a running job lies on the same unit within ``tolerance`` minutes.
    """
    d = losses[losses.a.notna()]
    ev_t, ev_u = np.asarray(event_t, float), np.asarray(event_unit, int)
    hit = np.zeros(len(ev_t), bool)
    by = {u: np.sort(g.S.values) for u, g in d.groupby("unit")}
    for i, (t, u) in enumerate(zip(ev_t, ev_u)):
        s = by.get(u)
        if s is not None:
            k = np.searchsorted(s, t - tolerance * 60)
            hit[i] = k < len(s) and s[k] <= t + tolerance * 60
    return hit.mean() if len(hit) else np.nan, hit


def recall_ratio_needed(pi):
    """How many times higher the recall on job-hitting events must be than the recall on the other events
    before a standard that counts events prefers the predictor that protects jobs."""
    return (1 - pi) / pi


# ------------------------------------------------------------------ alerts

def notifications(t, w=Window()):
    """Number of notifications an operator gets: a new one starts ``merge`` minutes after the last one started."""
    k, until = 0, -np.inf
    for x in np.sort(np.asarray(t, float)):
        if x >= until:
            k, until = k + 1, x + w.merge * 60
    return k


def thin(alerts, w=Window()):
    """Drop alerts of a unit that come within ``repeat`` minutes after its last kept alert."""
    d = alerts.sort_values(["unit", "t"], kind="stable")
    keep = np.zeros(len(d), bool)
    last_u, until = None, -np.inf
    for i, (t, u) in enumerate(zip(d.t.values, d.unit.values)):
        if u != last_u:
            last_u, until = u, -np.inf
        if t >= until:
            keep[i], until = True, t + w.repeat * 60
    return d[keep]


def _key(unit, t):
    return np.asarray(unit, float) * 1e11 + np.asarray(t, float)


def _places(alerts, losses, n_units, alert_jobs=None):
    """Where a warning must be raised to count for a loss: on the failing unit or, if ``alert_jobs`` is given
    (``jobs_at``: one row per alert and running job), on any unit of the interrupted job.

    Returns the sorted keys of the alerts, the place of every loss and the probability that one alert on a random
    unit falls there. For the second case ``losses`` needs the columns job and units (units held by the job)."""
    if alert_jobs is None:
        return (np.sort(_key(alerts.unit.values, alerts.t.values)), losses.unit.values,
                np.full(len(losses), 1 / n_units))
    jobs = pd.Index(losses.job.unique())
    code = jobs.get_indexer(alert_jobs.job.values)
    return (np.sort(_key(code[code >= 0], alert_jobs.t.values[code >= 0])), jobs.get_indexer(losses.job.values),
            np.minimum(losses.units.values / n_units, 1.0))


def caught(alerts, losses, n_units, w=Window(), need_job=True, alert_jobs=None):
    """For every loss: was there an alert on the unit inside the window while the job ran?
    Also the probability that the same alert times on random units would have caught it.
    With ``alert_jobs`` an alert on any unit of the job counts (see ``_places``)."""
    S = losses.S.values.astype(float)
    a = losses.a.values.astype(float) if need_job else np.full(len(S), -np.inf)
    lo, hi = np.maximum(S - w.early * 60, np.where(np.isnan(a), np.inf, a)), S - w.late * 60
    ok = hi > lo
    lo = np.where(ok, lo, hi)
    k, u, share = _places(alerts, losses, n_units, alert_jobs)
    hit = np.searchsorted(k, _key(u, hi), "right") > np.searchsorted(k, _key(u, lo), "left")
    s = np.sort(alerts.t.values.astype(float))
    n = np.searchsorted(s, hi, "right") - np.searchsorted(s, lo, "left")
    return hit & ok, np.where(ok, 1 - (1 - share) ** n, 0.0)


def saved_work(alerts, losses, w=Window(), checkpoint=None, safe_every=None, alert_jobs=None):
    """Node-hours that the first alert inside the window saves for every loss (0 if none).

    Saved: the work of the job from its start to the alert, if one checkpoint fits between the alert and the loss. With
    ``safe_every`` minutes between periodic checkpoints, only the work beyond the last one that was finished before the loss.
    With ``alert_jobs`` an alert on any unit of the job counts (see ``_places``)."""
    S, a = losses.S.values.astype(float), losses.a.values.astype(float)
    n = losses.nodes.values.astype(float)
    lo, hi = np.maximum(S - w.early * 60, np.where(np.isnan(a), np.inf, a)), S - w.late * 60
    ok = hi > lo
    k, u, _ = _places(alerts, losses, 1, alert_jobs)
    i = np.searchsorted(k, _key(u, np.where(ok, lo, hi)), "left")
    t = np.where(i < len(k), k[np.minimum(i, len(k) - 1)] - u * 1e11 if len(k) else np.nan, np.nan)
    ok &= (i < len(k)) & (t <= hi)
    work = np.where(ok, t - a, 0) / HOUR
    need = np.zeros(len(n)) if checkpoint is None else np.asarray(checkpoint(n), float) * 60
    if safe_every is not None and np.isfinite(safe_every):
        kept = np.floor(np.maximum(S - a - need, 0) / (safe_every * 60)) * (safe_every * 60)
        work = np.where(ok, np.maximum(t - a - kept, 0), 0) / HOUR
    work = np.where(ok & (need <= S - t), work, 0)
    return n * work


def gamma_lower(values, level=0.95):
    """One-sided lower limit of a sum over rare independent incidents with unequal values
    (gamma method of Fay and Feuer 1997; equals the exact Poisson limit when all values are the same)."""
    v = np.asarray(values, float)
    v = v[v > 0]
    if not len(v):
        return 0.0
    y, q = v.sum(), (v ** 2).sum()
    return q / (2 * y) * chi2.ppf(1 - level, 2 * y * y / q)


def gamma_upper(values, typical, level=0.95):
    """One-sided upper limit for the same sum. ``typical`` is the value one more incident would have (mean over all
    losses of the history); it also gives a limit when nothing was caught."""
    v = np.asarray(values, float)
    if v.sum() + typical <= 0:
        return np.inf
    y, q = v.sum() + typical, (v ** 2).sum() + typical ** 2
    return q / (2 * y) * chi2.ppf(level, 2 * y * y / q)


def evidence(alerts, losses, n_units, w=Window(), alert_jobs=None):
    """Hits counted by incident, the number expected from random units, and the one-sided p-value.
    With ``alert_jobs`` an alert on any unit of the job counts, and a job counts once per incident."""
    d = _with_incidents(losses[losses.a.notna()], w)
    if alert_jobs is not None:
        d = d.sort_values("S", kind="stable").drop_duplicates(["inc", "job"])
    hit, p = caught(alerts, d, n_units, w, alert_jobs=alert_jobs)
    inc = d.inc.values
    h = len(np.unique(inc[hit]))
    # an incident is caught at random if any of its losses is
    lam = (1 - pd.Series(np.log1p(-np.minimum(p, 1 - 1e-12))).groupby(inc).sum().pipe(np.exp)).sum() if len(d) else 0.0
    return dict(hits=h, jobs=int(hit.sum()), expected=float(lam), p=float(poisson.sf(h - 1, lam)) if h else 1.0)


# ------------------------------------------------------------------ worth

def checkpoint_minutes(memory_gb, node_gbps, system_gbps, share=0.3, nodes_per_link=1, copies=1):
    """Lower bound of the time of one checkpoint: ``share`` of the memory, whole file system free for the job.

    ``system_gbps`` = np.inf stands for disks inside the nodes. Data that exist only on the failed node are of no use,
    so such a checkpoint needs ``copies`` = 2: every node also stores the data of a partner node."""
    def f(n):
        n = np.asarray(n, float)
        rate = np.minimum(np.ceil(n / nodes_per_link) * node_gbps, system_gbps)
        return share * copies * memory_gb * n / rate / 60
    return f


def break_even(losses, jobs, checkpoint, w=Window(), safe_every=None):
    """Precision an alert needs to pay for itself: mean cost of one checkpoint / mean work saved by a hit.

    Cost: alerts fall on running jobs in proportion to their node time; each makes the job write one checkpoint.
    Saving: node-hours of an interrupted job up to ``late`` minutes before the loss, if the checkpoint fits;
    averaged over the jobs of an incident first, so an incident caught counts as one average job saved. ``safe_every``
    (minutes) is the interval of periodic checkpoints the job already makes. Then only the work beyond the last periodic
    checkpoint that was finished before the loss counts, as in ``bill``: nothing if that one was begun after the alert.
    """
    d = _with_incidents(losses[losses.a.notna()], w)
    run = ((d.S - d.a) / 60).clip(lower=0).values
    n = d.nodes.values.astype(float)
    need = np.asarray(checkpoint(n), float)
    kept = 0.0 if safe_every is None or np.isinf(safe_every) else np.floor(np.maximum(run - need, 0) / safe_every) * safe_every
    work = np.maximum(run - w.late - kept, 0)
    saved = pd.Series(n * np.where((run > w.late) & (need <= w.late), work, 0) / 60)
    benefit = saved.groupby(d.inc.values).mean().mean()
    m = jobs.nodes.values.astype(float)
    weight = m * (jobs.e.values - jobs.a.values)
    cost = (np.asarray(checkpoint(m)) / 60 * m * weight).sum() / weight.sum()
    return dict(cost=cost, benefit=benefit, precision=cost / benefit if benefit > 0 else np.inf)


class JobIndex:
    """Which jobs run on a unit at a given time. ``jobs`` has one row per job and unit: job, unit, a, e, nodes."""

    def __init__(self, jobs):
        j = jobs.sort_values(["unit", "a"], kind="stable")
        self.job, self.nodes = j.job.values, j.nodes.values
        self.start, self.end = j.a.values.astype(float), j.e.values.astype(float)
        unit = j.unit.values
        self.latest = pd.Series(self.end).groupby(unit).cummax().values   # latest end so far on this unit
        u, first, count = np.unique(unit, return_index=True, return_counts=True)
        self.span = {k: (i, i + c) for k, i, c in zip(u, first, count)}

    def at(self, alerts):
        """Columns t, job, nodes; one row per alert and running job."""
        t_, k_ = [], []
        for t, u in zip(alerts.t.values, alerts.unit.values):
            lo, hi = self.span.get(u, (0, 0))
            i = lo + np.searchsorted(self.start[lo:hi], t, "right") - 1
            while i >= lo and self.latest[i] > t:
                if self.end[i] > t:
                    t_.append(t)
                    k_.append(i)
                i -= 1
        k_ = np.array(k_, int)
        return pd.DataFrame(dict(t=np.array(t_, float), job=self.job[k_], nodes=self.nodes[k_]))


def jobs_at(alerts, jobs):
    """``JobIndex(jobs).at(alerts)`` for a single use."""
    return JobIndex(jobs).at(alerts)


def _one_per_job(alert_jobs, w):
    """The alerts that trigger a checkpoint: at most one per job and ``merge`` minutes. Sorted by job and time."""
    d = alert_jobs.sort_values(["job", "t"], kind="stable")
    job, t = pd.factorize(d.job.values)[0], d.t.values.astype(float)
    keep, last, until = np.zeros(len(d), bool), -1, -np.inf
    for i in range(len(d)):
        if job[i] != last:
            last, until = job[i], -np.inf
        if t[i] >= until:
            keep[i], until = True, t[i] + w.merge * 60
    return d[keep]


def actions(alert_jobs, checkpoint, w=Window()):
    """Checkpoints that the alerts trigger, at most one per job and ``merge`` minutes: their number and node-hours."""
    if not len(alert_jobs):
        return 0, 0.0
    n = _one_per_job(alert_jobs, w).nodes.values.astype(float)
    return len(n), float((np.asarray(checkpoint(n), float) / 60 * n).sum())


def bill(alert_jobs, losses, checkpoint, interval=np.inf, w=Window()):
    """What a deployment adds to a schedule that needs no predictor, and what it saves on top of it.

    Every alert makes the jobs on its unit write one checkpoint (at most one per job and ``merge`` minutes). Without
    alerts the jobs write one every ``interval`` minutes (np.inf: none). A checkpoint counts if it is finished before
    the loss, whenever the alert came and on whatever unit of the job. It saves the work since the last scheduled
    checkpoint that was finished in time. If the loss times may be late, set ``w.guard``: a checkpoint that was really
    written after the loss would otherwise look like one that was finished just before it.

    alert_jobs : ``jobs_at`` table (t, job, nodes); losses : with the column job, one row per lost job is used
    Returns the number of extra checkpoints, their node-hours, and the node-hours saved by incident (a Series).
    """
    d = _with_incidents(losses[losses.a.notna()], w).sort_values("S", kind="stable").drop_duplicates("job")
    saved = pd.Series(0.0, index=np.unique(d.inc.values))
    if not len(alert_jobs):
        return 0, 0.0, saved
    k = _one_per_job(alert_jobs, w)
    n = k.nodes.values.astype(float)
    spent = float((np.asarray(checkpoint(n), float) / 60 * n).sum())
    i = pd.Index(d.job.values).get_indexer(k.job.values)
    t, i = k.t.values.astype(float)[i >= 0], i[i >= 0]
    S, a, m = d.S.values.astype(float), d.a.values.astype(float), d.nodes.values.astype(float)
    need = np.asarray(checkpoint(m), float) * 60
    ok = (t > a[i]) & (t + need[i] + 60 * w.guard <= S[i])
    best = pd.Series(t[ok]).groupby(i[ok]).max()
    j = best.index.values.astype(int)
    step = np.asarray(interval, float) * 60
    kept = a[j] + (np.floor(np.maximum(S[j] - need[j] - a[j], 0) / step) * step if np.isfinite(step) else 0.0)
    v = m[j] * np.maximum(best.values - kept, 0) / HOUR
    return len(k), spent, saved.add(pd.Series(v).groupby(d.inc.values[j]).sum(), fill_value=0.0)


def schedule_cost(jobs, losses, checkpoint, interval=np.inf):
    """What a checkpoint every ``interval`` minutes costs and what is still lost, without any predictor.

    jobs : a, e, nodes (all jobs); losses : S, a, nodes, one row per lost job is used
    Returns node-hours used by the jobs, spent on checkpoints, and lost since the last one finished before the loss."""
    n, run = jobs.nodes.values.astype(float), (jobs.e.values - jobs.a.values) / 60
    d = losses[losses.a.notna() & (losses.S > losses.a)]
    if "job" in d:
        d = d.sort_values("S", kind="stable").drop_duplicates("job")
    m, at = d.nodes.values.astype(float), (d.S.values - d.a.values) / 60
    spent, kept = 0.0, 0.0
    if np.isfinite(interval):
        spent = (np.maximum(np.ceil(run / interval) - 1, 0) * np.asarray(checkpoint(n), float) / 60 * n).sum()
        kept = np.floor(np.maximum(at - np.asarray(checkpoint(m), float), 0) / interval) * interval
    return float((n * run).sum() / 60), float(spent), float((m * (at - kept)).sum() / 60)


def best_interval(jobs, losses, checkpoint, hours=(1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, np.inf)):
    """The interval in minutes, the same for all jobs, with the smallest cost of checkpoints and lost work
    (np.inf if writing none is best). Choose it on earlier data than the data it is used on."""
    return min((h * 60 for h in hours), key=lambda x: sum(schedule_cost(jobs, losses, checkpoint, x)[1:]))


def poisson_lower(h, level=0.95):
    """Exact one-sided lower limit of a Poisson mean after h events."""
    return 0.5 * chi2.ppf(1 - level, 2 * h) if h > 0 else 0.0


# ------------------------------------------------------------------ the decision

def score(candidates, losses, n_units, w=Window(), spent=None, checkpoint=None, safe_every=None, typical=0.0,
          alpha=0.05, alert_jobs=None, interval=None):
    """One row per candidate: incidents caught, expected by chance, p-value, notifications and, if ``spent`` is
    given, the node-hours saved, their lower and upper limit and the node-hours spent.

    candidates : dict name -> alerts
    spent      : dict name -> node-hours of the checkpoints its alerts trigger (``actions``)
    typical    : mean node-hours one caught incident saves (``break_even``), only used for the upper limit
    alert_jobs : dict name -> ``jobs_at`` table; then an alert on any unit of the interrupted job counts, not only one
                 on the failing unit (``losses`` needs the columns job and units)
    interval   : minutes between the checkpoints that jobs write without any predictor (np.inf: none); then saved and
                 spent come from ``bill``, which credits every checkpoint, and ``spent`` is not used (needs alert_jobs)
    A job counts once even if several of its nodes fail (column ``job`` if present, else its start and size).
    """
    d = _with_incidents(losses[losses.a.notna()], w)
    who = d.job.values if "job" in d else pd.factorize(pd.MultiIndex.from_arrays([d.a, d.nodes]))[0]
    rows = []
    for name, al in candidates.items():
        aj = None if alert_jobs is None else alert_jobs[name]
        e = evidence(al, d, n_units, w, aj)
        e.update(name=name, notifications=notifications(al.t.values, w))
        if interval is not None:
            _, cost, v = bill(aj, d, checkpoint, interval, w)
            e.update(saved=v.sum(), saved_low=gamma_lower(v.values, 1 - alpha),
                     saved_high=gamma_upper(v.values, typical, 1 - alpha), spent=cost)
        elif spent is not None:
            v = pd.Series(saved_work(al, d, w, checkpoint, safe_every, aj)) if len(al) else pd.Series(np.zeros(len(d)))
            per_job = v.groupby([d.inc.values, who]).max()
            per_incident = per_job.groupby(level=0).sum().values
            e.update(saved=per_incident.sum(), saved_low=gamma_lower(per_incident, 1 - alpha),
                     saved_high=gamma_upper(per_incident, typical, 1 - alpha), spent=spent[name])
        rows.append(e)
    return pd.DataFrame(rows).set_index("name") if rows else pd.DataFrame()


def choose(table, alpha=0.05, family=None):
    """Pick a candidate from a ``score`` table, or none.

    Gate 1: more incidents caught than random units would catch, at level alpha / number of candidates
            (``family`` overrides that number; 1 gives the uncorrected limit).
    Gate 2: the lower limit of the node-hours saved exceeds the node-hours spent (if they were computed).
    Among those that pass, the one that catches most incidents wins; ties go to fewer notifications.
    ``verdict``: "deploy" (both gates), "not worth it" (even the upper limit of the savings is below the cost)
    or "not proven" (more observation could still decide).
    """
    if not len(table):
        return None, table
    t = table.copy()
    t["gate1"] = (t.hits > 0) & (t.p < alpha / (family or len(t)))
    t["gate2"] = t.saved_low > t.spent if "spent" in t else True
    t["verdict"] = np.where(t.gate1 & t.gate2, "deploy", "not proven")
    if "spent" in t:
        t.loc[t.saved_high < t.spent, "verdict"] = "not worth it"
    ok = t[t.gate1 & t.gate2]
    pick = ok.sort_values(["hits", "notifications"], ascending=[False, True]).index[0] if len(ok) else None
    return pick, t


def decide(candidates, losses, n_units, w=Window(), alpha=0.05, spent=None, family=None, **worth):
    """``score`` followed by ``choose``; all candidates must be within the notification budget."""
    return choose(score(candidates, losses, n_units, w, spent, alpha=alpha, **worth), alpha, family)


# ------------------------------------------------------------------ checks of the standard itself

def shifted(candidates, start, stop, rng, margin=3 * 86400.0):
    """Move all alerts by one random time around a circle: keeps bursts and units, removes any link to failures."""
    span = stop - start
    s = rng.uniform(margin, span - margin)
    return {k: v.assign(t=start + (v.t - start + s) % span) for k, v in candidates.items()}


def synthetic(losses, recall, precision, n_units, start, stop, rng, lead=(30.0, 40.0), budget=None, w=Window()):
    """A predictor with known quality: warns on all failing units of a share ``recall`` of the incidents, ``lead``
    minutes ahead, plus random alerts so that a share ``precision`` of its notifications is right.
    ``budget`` (notifications per day): whole notifications are dropped at random until the rate fits."""
    d = _with_incidents(losses, w)
    groups = []
    for _, g in d.groupby("inc"):
        if rng.random() < recall:
            t = g.S.values - rng.uniform(*lead) * 60
            ok = (t >= start) & (t < stop) & ~(t <= g.a.values)
            if ok.any():
                groups.append(np.c_[t[ok], g.unit.values[ok]])
    # false notifications; the draw always returns its first argument and stays because it advances the random numbers
    extra = rng.binomial(int(np.ceil(len(groups) * (1 / precision - 1))), 1.0) if groups else 0
    groups += [np.array([[rng.uniform(start, stop), rng.integers(0, n_units)]]) for _ in range(extra)]
    if budget is not None and groups:
        rate = notifications(np.concatenate(groups)[:, 0], w) / ((stop - start) / 86400)
        if rate > budget:
            groups = [g for g in groups if rng.random() < budget / rate]
    a = np.concatenate(groups) if groups else np.empty((0, 2))
    return pd.DataFrame(dict(t=a[:, 0], unit=a[:, 1].astype(int))).sort_values("t", ignore_index=True)


def time_to_certify(recall, incidents_per_month, false_per_month, n_units, n_candidates=1, alpha=0.05, power=0.8,
                    w=Window(), longest=240):
    """Months of observation before gate 1 is passed with the given power. ``false_per_month``: alerts per month."""
    width = (w.early - w.late) * 60
    chance = 1 - (1 - 1 / n_units) ** (false_per_month / (30.4 * 86400) * width)
    for m in np.arange(0.5, longest + 0.5, 0.5):
        lam = incidents_per_month * m * chance
        need = 1
        while poisson.sf(need - 1, lam) >= alpha / n_candidates:
            need += 1
        if poisson.sf(need - 1, incidents_per_month * m * (recall + chance)) >= power:
            return m, need
    return np.inf, None
