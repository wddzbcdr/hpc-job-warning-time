"""Marconi100 with the toolkit only: which released model does each standard deploy at equal notification budgets?

Six test blocks of about four months. Before each block a standard sees all blocks so far (the alerts of the models with
thresholds from the validation block of that time) and deploys one model or none.
usage: m100.py DATA_DIR OUT_DIR TAG [repetitions of the positive control] [settings as JSON, see alcf.py]

TAG names the training run (seed0, seed1, seed2). Choices and results use the same losses. Setting "endpoint":
"NODE_FAIL" (default): jobs that the scheduler ended because of a node failure, if the failing node has a public label and
was scored before; "any node": such jobs if any of their nodes was scored before; "lost node": every job on a node that
fell silent and rebooted, whatever state the scheduler recorded, also COMPLETED; "lost node, not completed": of these,
the jobs that did not complete. "scheme": how checkpoints are stored, see systems.py. "with": the tag of a second table
of warnings whose sets are added; "models": the sets that compete (default "ABC"). "false": the set whose warnings
serve as the false warnings of the positive control, instead of single ones at random times and places."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import jobclock as jc
import systems

DATA, OUT, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 0
SET = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
NAME = TAG + ("_" + SET["name"] if "name" in SET else "")
BUDGETS, FOLDS = (0.1, 0.25, 0.5, 1, 2, 5), range(153, 159)
W = jc.Window(**{k: SET[k] for k in ("early", "late", "incident_gap", "merge", "guard") if k in SET})
LABEL = jc.Window(early=90, late=SET.get("label_late", 30))           # event standard: the window the published models were trained for
ANY, END = SET.get("credit", "job") == "job", SET.get("endpoint", "NODE_FAIL")
CHECKPOINT = systems.checkpoint("marconi100", SET.get("scheme"), SET.get("share", systems.SHARE))
TESTS = ["saved", "saved_low", "saved_high", "spent"]

read = lambda name: pd.read_parquet(DATA / f"marconi100_{name}.parquet")
A, at = read(f"alerts_{TAG}"), read(f"alert_jobs_{TAG}")
if "with" in SET:
    A = pd.concat([A, read(f"alerts_{SET['with']}")], ignore_index=True)
    at = pd.concat([at, read(f"alert_jobs_{SET['with']}")]).drop_duplicates(["unit", "t", "job"])
blocks, jobs = read("blocks").set_index("block"), read("jobs")
lost_all = read({"NODE_FAIL": "losses", "any node": "any_node_jobs"}.get(END, "lost_node_jobs"))
if END == "lost node, not completed":
    lost_all = lost_all[lost_all.state != "COMPLETED"].reset_index(drop=True)
elif END not in ("NODE_FAIL", "any node", "lost node"):
    raise SystemExit("unknown endpoint: " + END)
event_all = read("events").rename(columns={"t": "S"}).assign(a=np.nan)
lost_all["S"] += 60 * SET.get("shift_S", 0)                           # robustness: error of the loss time
if "incident_gap" in SET:                                             # otherwise the incidents of the list
    lost_all["inc"] = jc.incidents(lost_all.S.values, W.incident_gap)
lost, event = (d[d.m > 0] for d in (lost_all, event_all))             # m > 0: the models scored the node before
known = lost_all.sort_values("S").drop_duplicates("job")
INTERVAL = {f: 60.0 * SET["hours"] if "hours" in SET                          # from the data before each block
            else SET.get("factor", 1) * systems.interval(jobs, known, blocks.start[f], CHECKPOINT) for f in FOLDS}
UNITS = int(round(blocks.units.mean()))
STANDARDS = ("events", "jobs", "test 1", "tests 1 and 2")


def history(fold, budget, model):
    a = A[(A["set"] == model) & (A.budget == budget)]
    past = [a[(a.fold == b) & (a.part == "t")] for b in range(153, fold - 1)]
    first = [a[(a.fold == 153) & (a.part == "v")]] if fold > 153 else []
    return pd.concat(first + past + [a[(a.fold == fold) & (a.part == "v")]])


def on_jobs(g):
    return at.merge(g[["unit", "t"]].drop_duplicates(), on=["unit", "t"])[["t", "job", "nodes"]]


def events_table(cands, blocks_seen):
    e = event[event.block.isin(blocks_seen)]
    t = {}
    for k, g in cands.items():
        hit, p = jc.caught(g, e, UNITS, LABEL, need_job=False)
        t[k] = dict(hits=int(hit.sum()), p=jc.core.poisson.sf(hit.sum() - 1, p.sum()) if hit.any() else 1.0,
                    notifications=jc.notifications(g.t.values, W))
    return pd.DataFrame(t).T


worth = {}
for f in FOLDS:
    seen = lost_all[lost_all.S < blocks.start[f]]
    worth[f] = jc.break_even(seen.drop_duplicates("job"), jobs[jobs.a < blocks.start[f]], CHECKPOINT, W,
                             safe_every=INTERVAL[f] if ANY else None)
print("interval by fold, hours", {f: v / 60 for f, v in INTERVAL.items()})
print("break-even precision by fold", {f: round(v["precision"], 4) for f, v in worth.items()})


def score(cands, where, fold):
    """cands: name -> (alerts, jobs at the alerts)"""
    al, aj = {k: v[0] for k, v in cands.items()}, {k: v[1] for k, v in cands.items()}
    if ANY:
        return jc.score(al, where, UNITS, W, checkpoint=CHECKPOINT, typical=worth[fold]["benefit"], alert_jobs=aj, interval=INTERVAL[fold])
    return jc.score(al, where, UNITS, W, checkpoint=CHECKPOINT, typical=worth[fold]["benefit"],
                    spent={k: jc.actions(v, CHECKPOINT, W)[1] for k, v in aj.items()})


def pick(e, t):
    """e: events table, t: score table"""
    chance = t.drop(columns=TESTS)
    return dict(zip(STANDARDS, (jc.choose(e, family=1)[0], jc.choose(chance, family=1)[0], jc.choose(chance)[0], jc.choose(t)[0])))


def outcome(cand, fold):
    if cand is None or not len(cand[0]):
        return dict(later=0, expected=0.0, saved=0.0, spent=0.0, checkpoints=0, alerts=0, notifications=0,
                    days=blocks.days[fold])
    now = lost[lost.block == fold]
    e = jc.evidence(cand[0], now, UNITS, W, cand[1] if ANY else None)
    n, spent, saved = jc.bill(cand[1], now, CHECKPOINT, INTERVAL[fold], W)
    return dict(later=e["hits"], expected=e["expected"], saved=saved.sum(), spent=spent, checkpoints=n,
                alerts=len(cand[0]), notifications=jc.notifications(cand[0].t.values, W), days=blocks.days[fold])      # days with data


rows, cache = [], {}
for f in FOLDS:
    seen = list(range(152, f))
    for b in BUDGETS:
        c = {m: history(f, b, m) for m in SET.get("models", "ABC")}
        c = {m: (g, on_jobs(g)) for m, g in c.items()}
        cache[f, b] = events_table({m: v[0] for m, v in c.items()}, seen), score(c, lost[lost.block.isin(seen)], f)
        for std, k in pick(*cache[f, b]).items():
            now = None
            if k:
                g = A[(A["set"] == k) & (A.budget == b) & (A.fold == f) & (A.part == "t")]
                now = g, on_jobs(g)
            rows.append(dict(tag=TAG, fold=f, budget=b, standard=std, pick=k or "none", **outcome(now, f)))
R = pd.DataFrame(rows)
R.to_csv(OUT / f"m100_choice_{NAME}.csv", index=False)
pd.concat({k: v[1] for k, v in cache.items()}, names=["fold", "budget"]).to_csv(OUT / f"m100_scores_{NAME}.csv")
print(R.assign(deployed=R.pick != "none").groupby("standard", sort=False)[["deployed", "later", "expected", "saved", "spent"]].sum().round(2).to_string())


def firsts(t):
    """the times at which a new notification starts, as jc.notifications counts them"""
    out, until = [], -np.inf
    for x in np.unique(t):
        if x >= until:
            out.append(x)
            until = x + W.merge * 60
    return np.array(out)


if REPS and "false" in SET:                                           # PROTOCOL_v1_addendum_AI.md
    # Timely warnings replace a random part of the notifications of a real model: at most half, and the number of notifications stays the same.
    rng, got = np.random.default_rng(3), []
    index = jc.JobIndex(read("job_rows"))
    empty = event_all[~event_all.job].drop(columns="job").assign(inc=lambda d: d.S)          # events of nodes without a job
    for f in FOLDS:
        seen, start = lost[lost.block.isin(range(152, f))], blocks.start[f]
        for b in (0.5, 1, 2, 5):
            now = {m: A[(A["set"] == m) & (A.budget == b) & (A.fold == f) & (A.part == "t")] for m in SET.get("models", "ABC")}
            alone = {m: outcome((g, on_jobs(g)), f) for m, g in now.items()}
            real = pd.concat([history(f, b, SET["false"]), now[SET["false"]]])[["unit", "t"]]
            real_jobs, first = on_jobs(real), firsts(real.t.values)
            k_real, k_jobs = (np.searchsorted(first, d.t.values, "right") for d in (real, real_jobs))
            e, t = cache[f, b]
            for r in (0.1, 0.2, 0.4, 0.8):
                for _ in range(REPS):
                    past, late = {}, {}
                    for k, target in (("useful", lost_all), ("useless", empty)):
                        right = jc.synthetic(target, r, 1.0, UNITS, blocks.start[152], blocks.stop[f], rng, w=W)
                        own = firsts(right.t.values)
                        n = min(len(own), len(first) // 2)
                        right = right[np.isin(np.searchsorted(own, right.t.values, "right"), 1 + rng.choice(len(own), n, replace=False))]
                        gone = 1 + rng.choice(len(first), n, replace=False)
                        g = pd.concat([real[~np.isin(k_real, gone)], right[["unit", "t"]]])
                        j = pd.concat([real_jobs[~np.isin(k_jobs, gone)], index.at(right)])
                        past[k], late[k] = (g[g.t < start], j[j.t < start]), outcome((g[g.t >= start], j[j.t >= start]), f)
                        late[k]["right"] = n / len(first)
                    table = pd.concat([t, score(past, seen, f)])
                    p = pick(pd.concat([e, events_table({k: v[0] for k, v in past.items()}, list(range(152, f)))]), table)
                    verdict = jc.choose(table)[1].verdict                  # what both tests say about the useful and the useless one
                    p["test 1 and point estimate"] = jc.choose(table.assign(saved_low=table.saved))[0]      # test 2 without its confidence limit
                    for std, k in {**p, "always the useful one": "useful"}.items():
                        o = late[k] if k in late else alone[k] if k else outcome(None, f)
                        got.append((SET["false"], f, b, r, round(late["useful"]["right"], 4), verdict["useful"], verdict["useless"], std,
                                    k if k in late else "none" if k is None else "real model", o["later"], round(o["expected"], 3), round(o["saved"], 1), round(o["spent"], 1)))
    G = pd.DataFrame(got, columns=["false", "fold", "budget", "recall", "right", "verdict_useful", "verdict_useless", "standard", "pick", "later", "expected", "saved", "spent"])
    print("control with the false warnings of set", SET["false"])
    print(G.groupby(["recall", "standard"], sort=False).pick.value_counts(normalize=True).unstack(fill_value=0).round(3).to_string())
    print(G.assign(net=G.saved - G.spent).groupby(["standard", "recall"], sort=False)[["later", "net"]].mean().unstack().round(2).to_string())
    G.to_csv(OUT / f"m100_control_{NAME}.csv", index=False)
elif REPS:
    rng, got = np.random.default_rng(2), []
    index = jc.JobIndex(read("job_rows"))
    empty = event_all[~event_all.job].drop(columns="job").assign(inc=lambda d: d.S)          # events of nodes without a job
    start, stop = blocks.start[152], blocks.stop[158]
    for r in (0.1, 0.2, 0.4, 0.8):
        for _ in range(REPS):
            for f in FOLDS:
                seen = lost[lost.block.isin(range(152, f))]
                for b in (0.5, 1, 2, 5):
                    syn = {"useful": jc.synthetic(lost_all, r, 0.5, UNITS, start, stop, rng, budget=b, w=W),
                           "useless": jc.synthetic(empty, r, 0.5, UNITS, start, stop, rng, budget=b, w=W)}
                    past = {k: g[g.t < blocks.start[f]] for k, g in syn.items()}
                    e, t = cache[f, b]
                    p = pick(pd.concat([e, events_table(past, list(range(152, f)))]),
                             pd.concat([t, score({k: (g, index.at(g)) for k, g in past.items()}, seen, f)]))
                    for std, k in p.items():
                        now = 0
                        if k in syn:
                            g = syn[k][(syn[k].t >= blocks.start[f]) & (syn[k].t <= blocks.stop[f])]
                            now = outcome((g, index.at(g)), f)["later"] if len(g) else 0
                        got.append((r, std, k if k in syn else ("none" if k is None else "real model"), now))
    G = pd.DataFrame(got, columns=["recall", "standard", "pick", "later"])
    print("positive control: share of choices, all folds and budgets")
    print(G.groupby(["recall", "standard"], sort=False).pick.value_counts(normalize=True).unstack(fill_value=0).round(2).to_string())
    print("incidents protected per fold")
    print(G.groupby(["standard", "recall"], sort=False).later.mean().unstack().round(2).to_string())
    G.to_csv(OUT / f"m100_control_{NAME}.csv", index=False)
