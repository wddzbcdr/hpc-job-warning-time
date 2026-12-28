"""A second implementation of the two tests, written from the text of the paper and not from the library jobclock.

It reads the reduced tables, walks through warnings and jobs one by one with plain loops, and compares every number with the
results of the library: checkpoint intervals, incidents warned in time, numbers expected by chance, node-hours saved with
their lower and upper limits, node-hours spent, notifications, verdicts, and the final choices. Nothing is imported from the library.

usage: second_implementation.py TABLES RESULTS system [system ...] [--setting NAME JSON]     systems: mira theta intrepid stampede m100 m100_lost_node m100_any_node m100_graafe
With --setting it checks one row of the table with other settings (results/robust; second_variants.py runs all of them). The keys of JSON are those of the examples of the toolkit.
"""
import bisect
import json
import math
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

TABLES, RESULTS, SYSTEMS, NAME, SET = sys.argv[1], sys.argv[2], sys.argv[3:], None, {}
if "--setting" in SYSTEMS:
    k = SYSTEMS.index("--setting")
    SYSTEMS, NAME, SET = SYSTEMS[:k], SYSTEMS[k + 1], json.loads(SYSTEMS[k + 2])
MIN, HOUR, DAY = 60.0, 3600.0, 86400.0
EARLY, LATE, GAP, MERGE = (SET.get(k, v) * MIN for k, v in (("early", 90), ("late", 15), ("incident_gap", 30), ("merge", 60)))      # window of test 1, gap between incidents, repeated notifications
SHARE, GUARD, SHIFT = SET.get("share", 0.3), SET.get("guard", 0) * MIN, SET.get("shift_S", 0) * MIN                                  # memory written, guard of the extra checkpoints, error of the loss time
BUDGETS = (0.1, 0.25, 0.5, 1, 2, 5)
INTERVALS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, math.inf)


def read(name):
    d = pd.read_parquet(f"{TABLES}/{name}.parquet")
    if "S" in d and SHIFT:
        d["S"] += SHIFT
    if "ended_within" in SET and name.endswith("_losses"):
        d = d[d.E - d.S <= SET["ended_within"] * MIN]
    return d


# ---------------------------------------------------------------- cost of a checkpoint, typed from the table in the appendix
def checkpoint_minutes(system, nodes):
    """0.3 of the memory of every node (SHARE); speed: links in use times link speed, not more than the file system"""
    nodes = max(nodes, 1)
    if system == "m100":                                   # own copy and a copy on a partner node, 320 GB, 2 GB/s per node
        return 2 * SHARE * 320 / 2 / 60
    memory, link, per_link, total = {"mira": (16, 4.0, 128, 240.0), "theta": (208, 1.0, 1, 172.0),
                                     "intrepid": (2, 1.25, 64, 84.0), "stampede": (32, 1.0, 1, 150.0)}[system]
    return SHARE * memory * nodes / min(link * math.ceil(nodes / per_link), total) / 60


# ---------------------------------------------------------------- bookkeeping
def number_incidents(times, gap=GAP):
    """1, 1, 2, ... in the order given: a new incident starts more than half an hour after the loss before"""
    order, label, last, current = sorted(range(len(times)), key=lambda i: times[i]), [0] * len(times), None, 0
    for i in order:
        if last is None or times[i] - last > gap:
            current += 1
        label[i], last = current, times[i]
    return label


def count_notifications(times):
    n, until = 0, -math.inf
    for t in sorted(times):
        if t >= until:
            n, until = n + 1, t + MERGE
    return n


def best_interval(system, jobs, lost):
    """jobs: (start, end, nodes) arrays; lost: list of (loss, start, nodes), one per job. Hours."""
    if "hours" in SET:
        return math.inf if SET["hours"] > 1e6 else SET["hours"]
    a, e, n = jobs
    size, where = np.unique(n, return_inverse=True)
    cost = np.array([checkpoint_minutes(system, k) for k in size])[where] / 60 * n
    best, result = math.inf, None
    for h in INTERVALS:
        total = 0.0
        if h < math.inf:
            run = e - a
            writes = np.floor(run / (h * HOUR))
            writes -= (writes * h * HOUR == run) & (writes > 0)      # no checkpoint at the very end of a job
            total = float((writes * cost).sum())
        for S, start, nodes in lost:
            if S <= start:                                       # the node was lost before the job started
                continue
            saved = 0.0
            if h < math.inf:
                k = 1
                while start + k * h * HOUR + checkpoint_minutes(system, nodes) * MIN <= S + 1e-6:
                    saved, k = k * h * HOUR, k + 1
            total += nodes * (S - start - saved) / HOUR
        if total < best:
            best, result = total, h
    return result * SET.get("factor", 1)


# ---------------------------------------------------------------- what warnings do
def replay(system, warned, lost, hours):
    """warned: (time, job, nodes) of every warning that falls on a running job; lost: job -> (loss, start, nodes, incident).
    Every job keeps the time from which its work is safe. Returns checkpoints, their node-hours, work saved by incident."""
    next_allowed, safe_with, n, spent = defaultdict(lambda: -math.inf), {}, 0, 0.0
    for t, job, nodes in sorted(warned):
        if t < next_allowed[job]:
            continue
        next_allowed[job] = t + MERGE
        minutes = checkpoint_minutes(system, nodes)
        n, spent = n + 1, spent + minutes / 60 * nodes
        if job in lost:
            S, start, size, _ = lost[job]
            if t > start and t + checkpoint_minutes(system, size) * MIN + GUARD <= S:
                safe_with[job] = max(t, safe_with.get(job, -math.inf))
    saved = defaultdict(float)
    for job, t in safe_with.items():
        S, start, size, inc = lost[job]
        regular, k = start, 1
        while hours < math.inf and start + k * hours * HOUR + checkpoint_minutes(system, size) * MIN <= S:
            regular, k = start + k * hours * HOUR, k + 1
        saved[inc] += size * max(t - regular, 0.0) / HOUR
    return n, spent, saved


def warned_in_time(all_times, by_job, losses, units):
    """losses: (loss, start, job, units held, incident). Incidents with a timely warning, expected number, p-value."""
    times, hit, miss_all, seen = sorted(all_times), set(), defaultdict(lambda: 1.0), set()
    for S, start, job, held, inc in sorted(losses):
        if (inc, job) in seen:
            continue
        seen.add((inc, job))
        lo, hi = max(S - EARLY, start), S - LATE
        k = bisect.bisect_right(times, hi) - bisect.bisect_left(times, lo) if hi > lo else 0
        miss_all[inc] *= (1 - min(held / units, 1.0)) ** k
        if hi > lo and any(lo <= t <= hi for t in by_job.get(job, ())):
            hit.add(inc)
    expected = sum(1 - q for q in miss_all.values())
    p = 1.0
    if hit:                                               # P(Poisson >= h), summed term by term
        term, below = math.exp(-expected), 0.0
        for i in range(len(hit)):
            below += term
            term *= expected / (i + 1)
        p = max(1 - below, 0.0) if below < 1 - 1e-9 else float(stats.poisson.sf(len(hit) - 1, expected))
    return len(hit), expected, p


def lower_limit(values):
    v = [x for x in values if x > 0]
    if not v:
        return 0.0
    mean, var = sum(v), sum(x * x for x in v)
    return float(stats.gamma.ppf(0.05, mean * mean / var, scale=var / mean))


def upper_limit(values, typical):
    """the same with one more incident, which would save as much as a warning 15 minutes (LATE) ahead saves on average"""
    mean, var = sum(values) + typical, sum(x * x for x in values) + typical * typical
    return float(stats.gamma.ppf(0.95, mean * mean / var, scale=var / mean))


def average_saving(system, lost, hours):
    """lost: job -> (loss, start, nodes, incident). Work beyond the last scheduled checkpoint that a warning 15 minutes (LATE)
    before the loss saves, if the checkpoint can be finished; mean over the jobs of an incident, then over incidents."""
    per = defaultdict(list)
    for S, start, size, inc in lost.values():
        safe, k, need = start, 1, checkpoint_minutes(system, size) * MIN
        while hours < math.inf and start + k * hours * HOUR + need <= S:
            safe, k = start + k * hours * HOUR, k + 1
        t = S - LATE
        per[inc].append(size * max(t - safe, 0.0) / HOUR if t > start and need <= LATE else 0.0)
    return sum(sum(v) / len(v) for v in per.values()) / len(per)


def table_row(system, g, on_jobs, losses, bill, units, hours, typical=None):
    by_job = defaultdict(list)
    for t, j, _ in on_jobs:
        by_job[j].append(t)
    h, lam, p = warned_in_time(g, by_job, losses, units)
    n, spent, saved = replay(system, on_jobs, bill, hours)
    row = dict(hits=h, expected=lam, p=p, notifications=count_notifications(g), saved=sum(saved.values()),
               saved_low=lower_limit(saved.values()), spent=spent, checkpoints=n)
    if typical is not None:
        row["saved_high"] = upper_limit(list(saved.values()), typical)
    return row


def choose(rows, tests):
    K, ok = len(rows), []
    for name, r in rows.items():
        good = r["hits"] > 0 and r["p"] < (0.05 if tests == "jobs" else 0.05 / K)
        if tests == "tests 1 and 2":
            good = good and r["saved_low"] > r["spent"]
        if good:
            ok.append((-r["hits"], r["notifications"], name))
    return min(ok)[2] if ok else "none"


# ---------------------------------------------------------------- comparison
checks = {"equal": 0, "different": []}


def compare(what, mine, theirs, tol=1e-6):
    same = mine == theirs if isinstance(mine, str) else abs(mine - theirs) <= tol * max(1.0, abs(theirs))
    if same:
        checks["equal"] += 1
    else:
        checks["different"].append((what, mine, theirs))


def compare_row(what, r, theirs):
    for k in ("hits", "expected", "p", "notifications", "saved", "saved_low", "saved_high", "spent"):
        compare(f"{what} {k}", float(r[k]), float(theirs[k]))


rows_of = lambda d, *c: list(zip(*(d[x].values.tolist() for x in c)))


def lost_jobs(d, incident):
    """first loss of every job: job -> (loss, start, nodes, incident)"""
    out = {}
    for S, start, job, nodes, inc in sorted(zip(d.S.tolist(), d.a.tolist(), d.job.tolist(), d.nodes.tolist(), incident)):
        out.setdefault(job, (S, start, nodes, inc))
    return out


def alcf(system):
    m = json.load(open(f"{TABLES}/{system}_meta.json"))
    A, L, J = read(f"{system}_alerts"), read(f"{system}_losses"), read(f"{system}_jobs")
    L = L[L.a.notna()]
    inc = number_incidents(L.S.tolist())
    L = L.assign(inc=inc)
    first, last = L[(L.S >= m["t0"]) & (L.S < m["cut"])], L[(L.S >= m["cut"]) & (L.S < m["t1"])]
    j = J[(J.a >= m["t0"]) & (J.a < m["cut"])]
    hours = best_interval(system, (j.a.values.astype(float), j.e.values.astype(float), j.nodes.values.astype(float)),
                          rows_of(first, "S", "a", "nodes"))
    print(system, "interval", hours, "h")
    units, days = int(m["n_units"]), (m["cut"] - m["t0"]) / DAY
    mine, theirs = {}, pd.read_csv(f"{RESULTS}/{system}{'_' + NAME if NAME else ''}_rules.csv").set_index("name")
    parts = {"first": first, "last": last}
    loss = {k: rows_of(d, "S", "a", "job", "units", "inc") for k, d in parts.items()}
    bill = {k: lost_jobs(d, d.inc.tolist()) for k, d in parts.items()}
    groups, typical = dict(tuple(A.groupby("rule"))), average_saving(system, bill["first"], hours)
    for rule, g in groups.items():
        g = g[(g.t >= m["t0"]) & (g.t < m["cut"])]
        if count_notifications(g.t.tolist()) / days > max(BUDGETS):
            continue
        mine[rule] = table_row(system, g.t.tolist(), rows_of(g[g.job >= 0], "t", "job", "nodes"), loss["first"], bill["first"], units, hours, typical)
        compare_row(f"{system} {rule}", mine[rule], theirs.loc[rule])
    compare(f"{system} number of rules", float(len(mine)), float(len(theirs)))
    for rule, r in mine.items():
        passes = r["hits"] > 0 and r["p"] < 0.05 / len(mine) and r["saved_low"] > r["spent"]
        compare(f"{system} {rule} verdict", "deploy" if passes else "not worth it" if r["saved_high"] < r["spent"] else "not proven", theirs.verdict[rule])
    C = pd.read_csv(f"{RESULTS}/{system}{'_' + NAME if NAME else ''}_choice.csv")
    for b in BUDGETS:
        fit = {k: r for k, r in mine.items() if r["notifications"] / days <= b}
        for test in ("jobs", "test 1", "tests 1 and 2"):
            their = C[(C.budget == b) & (C.standard == test)].iloc[0]
            compare(f"{system} choice {test} {b}", choose(fit, test), their["pick"])
        for their in C[(C.budget == b) & (C["pick"] != "none")].itertuples():
            g = groups[their.pick]
            g = g[(g.t >= m["cut"]) & (g.t < m["t1"])]
            r = table_row(system, g.t.tolist(), rows_of(g[g.job >= 0], "t", "job", "nodes"), loss["last"], bill["last"], units, hours)
            for x, y in (("hits", "later"), ("expected", "expected"), ("saved", "saved"), ("spent", "spent"), ("checkpoints", "checkpoints"), ("notifications", "notifications")):
                compare(f"{system} later {their.standard} {b} {y}", float(r[x]), float(getattr(their, y)))


def stampede():
    m = json.load(open(f"{TABLES}/stampede_meta.json"))
    A, L, X, J = read("stampede_alerts"), read("stampede_losses"), read("stampede_lost_jobs"), read("stampede_jobs")
    L, X = L.assign(inc=number_incidents(L.S.tolist())), X.assign(inc=number_incidents(X.S.tolist()))
    before = X[X.a.notna() & (X.S < m["cut"])].sort_values("S").drop_duplicates("job")
    j = J[J.a < m["cut"]]
    hours = best_interval("stampede", (j.a.values.astype(float), j.e.values.astype(float), j.nodes.values.astype(float)), rows_of(before, "S", "a", "nodes"))
    print("stampede interval", hours, "h")
    part = lambda d, lo, hi: d[(d.S >= lo) & (d.S < hi)]
    loss = {k: rows_of(part(L, *w), "S", "a", "job", "units", "inc") for k, w in (("cand", (m["start"], m["cut"])), ("later", (m["cut"], m["t1"])))}
    bill = {k: lost_jobs(d, d.inc.tolist()) for k, d in (("cand", part(X[X.a.notna()], m["start"], m["cut"])), ("later", part(X[X.a.notna()], m["cut"], m["t1"])))}
    typical = average_saving("stampede", bill["cand"], hours)
    S, C = (pd.read_csv(f"{RESULTS}/stampede{'_' + NAME if NAME else ''}_{x}.csv") for x in ("scores", "choice"))
    for (seed, b), g in A[A.part == "cand"].groupby(["seed", "budget"]):
        mine = {}
        for model, x in g.groupby("model"):
            mine[model] = table_row("stampede", x.t.tolist(), rows_of(x, "t", "job", "nodes"), loss["cand"], bill["cand"], m["n_units"], hours, typical)
            compare_row(f"stampede {seed} {b} {model}", mine[model], S[(S.seed == seed) & (S.budget == b) & (S.name == model)].iloc[0])
        for their in C[(C.seed == seed) & (C.budget == b)].itertuples():
            compare(f"stampede choice {seed} {b} {their.standard}", choose(mine, their.standard), their.pick)
            if their.pick != "none":
                x = A[(A.part == "later") & (A.seed == seed) & (A.budget == b) & (A.model == their.pick)]
                r = table_row("stampede", x.t.tolist(), rows_of(x, "t", "job", "nodes"), loss["later"], bill["later"], m["n_units_later"], hours)
                for p, q in (("hits", "later"), ("expected", "expected"), ("saved", "saved"), ("spent", "spent"), ("checkpoints", "checkpoints"), ("notifications", "notifications")):
                    compare(f"stampede later {seed} {b} {their.standard} {q}", float(r[p]), float(getattr(their, q)))


def m100(endpoint="partner", losses="marconi100_losses", clock="E", seeds=("seed0", "seed1", "seed2"), models="ABC", more=None):
    """clock: the column whose gaps separate the incidents; recorded ends for jobs ended as NODE_FAIL, losses for lost nodes
    more: a second table of warnings, for predictors that compete with ours"""
    blocks = read("marconi100_blocks").set_index("block")
    units, J, L = int(round(blocks.units.mean())), read("marconi100_jobs"), read(losses)
    if SET.get("endpoint") == "lost node, not completed":
        L = L[L.state != "COMPLETED"]
    L = L.assign(inc=number_incidents(L["S" if "incident_gap" in SET else clock].tolist()))
    known, use = L.sort_values("S").drop_duplicates("job"), L[L.m > 0]
    hours, typical = {}, {}
    for f in range(153, 159):
        j, k = J[J.a < blocks.start[f]], known[known.S < blocks.start[f]]
        hours[f] = best_interval("m100", (j.a.values.astype(float), j.e.values.astype(float), j.nodes.values.astype(float)), rows_of(k, "S", "a", "nodes"))
        typical[f] = average_saving("m100", lost_jobs(k, k.inc.tolist()), hours[f])
    print("m100", endpoint, "intervals by block", hours)
    for tag in seeds[:1 if NAME else 3]:                                           # the other settings use one training run
        A, at = read(f"marconi100_alerts_{tag}"), read(f"marconi100_alert_jobs_{tag}")
        if more:
            A = pd.concat([A, read(f"marconi100_alerts_{more}")])
            at = pd.concat([at, read(f"marconi100_alert_jobs_{more}")]).drop_duplicates(["unit", "t", "job"])
        S, C = (pd.read_csv(f"{RESULTS}/m100_{x}_{tag}_{NAME or endpoint}.csv") for x in ("scores", "choice"))
        on = defaultdict(list)
        for u, t, j, n in rows_of(at, "unit", "t", "job", "nodes"):
            on[u, t].append((t, j, n))
        for f in range(153, 159):
            seen = use[(use.block >= 152) & (use.block < f)]
            loss, bill = rows_of(seen, "S", "a", "job", "units", "inc"), lost_jobs(seen, seen.inc.tolist())
            now = use[use.block == f]
            loss_now, bill_now = rows_of(now, "S", "a", "job", "units", "inc"), lost_jobs(now, now.inc.tolist())
            for b in BUDGETS:
                x, mine = A[A.budget == b], {}
                for model in models:
                    y = x[x["set"] == model]
                    # thresholds of the past: validation part of the first block, test parts of the blocks before the last one, validation part now
                    use_ = (y.part == "v") & (y.fold == f) | (y.part == "v") & (y.fold == 153) | (y.part == "t") & (y.fold < f - 1)
                    y = y[use_]
                    places = set(zip(y.unit.tolist(), y.t.tolist()))
                    mine[model] = table_row("m100", y.t.tolist(), [r for p in places for r in on.get(p, ())], loss, bill, units, hours[f], typical[f])
                    compare_row(f"m100 {endpoint} {tag} {f} {b} {model}", mine[model], S[(S.fold == f) & (S.budget == b) & (S.name == model)].iloc[0])
                for their in C[(C.fold == f) & (C.budget == b)].itertuples():
                    if their.standard != "events":
                        compare(f"m100 {endpoint} choice {tag} {f} {b} {their.standard}", choose(mine, their.standard), their.pick)
                    if their.pick != "none":
                        y = x[(x["set"] == their.pick) & (x.fold == f) & (x.part == "t")]
                        places = set(zip(y.unit.tolist(), y.t.tolist()))
                        r = table_row("m100", y.t.tolist(), [q for p in places for q in on.get(p, ())], loss_now, bill_now, units, hours[f])
                        for p, q in (("hits", "later"), ("expected", "expected"), ("saved", "saved"), ("spent", "spent"), ("checkpoints", "checkpoints"), ("notifications", "notifications")):
                            compare(f"m100 {endpoint} later {tag} {f} {b} {their.standard} {q}", float(r[p]), float(getattr(their, q)))


def m100_lost_node():
    m100("lost_node", "marconi100_lost_node_jobs", "S")


def m100_any_node():
    m100("any_node", "marconi100_any_node_jobs")


def m100_graafe():
    """GRAAFE alone and beside our three predictors, with one scale for the machine (G) or for each rack (H); RESULTS: results/graafe/choice"""
    for scale, model in (("machine", "G"), ("rack", "H")):
        m100(f"graafe_{scale}_alone", seeds=("seed0",), models=model, more="graafe")
        m100(f"graafe_{scale}_with", models="ABC" + model, more="graafe")


for s in SYSTEMS:
    n = checks["equal"], len(checks["different"])
    {"stampede": stampede, "m100": m100, "m100_lost_node": m100_lost_node, "m100_any_node": m100_any_node, "m100_graafe": m100_graafe}.get(s, lambda: alcf(s))()
    print(f"{s}: {checks['equal'] - n[0]} numbers equal, {len(checks['different']) - n[1]} different", flush=True)
for d in checks["different"][:20]:
    print("different:", *d)
sys.exit(1 if checks["different"] else 0)
