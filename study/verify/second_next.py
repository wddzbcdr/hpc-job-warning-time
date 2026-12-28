"""Second program for the help that a warning gives to the next job (Section 4.4; supplement, "Help for the next job"), written from the text of the paper. It uses neither the library nor the first program.

A unit is drained for some hours after a warning, or after it failed: then from the recorded end of the interrupted job on, on Marconi100 from ten minutes after the loss of the node. A job that is lost
later is avoided if its failing unit was drained when the job started. Saved: the work since its last scheduled checkpoint. Displaced: the node-hours that jobs started on the drained unit spent there
until the unit came back. The program goes from job to job; the first program goes from window to window. The places of the jobs come from the public job tables, those of the failures on Mira from the
event that names the lost task.

usage: second_next.py TABLES RESULTS RAW EVENTS HOSTS.parquet OUT.csv [system ...]     systems: m100 stampede theta mira
RAW: folder (with subfolders) with the public job tables ANL-ALCF-DJC-{MIRA,THETA}_*.csv.gz; EVENTS: event logs of Mira with the columns RECID, BLOCK and LOCATION, and warn.npz with the names of the
node boards that the stored tables number; HOSTS: one row per job and host of Stampede"""
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import gamma, poisson

TABLES, RESULTS, RAW, EVENTS, HOSTS, OUT = sys.argv[1:7]
STORE = dict(stampede=(32, 1, 1, 150, 3), mira=(16, 128, 4, 240, 8), theta=(208, 1, 1, 172, 16))    # memory per node (GB), nodes per link, link (GB/s), file system (GB/s), best interval (hours)
HOURS, WEEK = (6, 24, 72, 168), 7 * 86400
read = lambda name: pd.read_parquet(f"{TABLES}/{name}.parquet")


def incidents(t):
    order = np.argsort(t, kind="stable")
    out = np.empty(len(t), int)
    out[order] = np.cumsum(np.r_[0, np.diff(np.asarray(t, float)[order]) > 1800])
    return out


def lost_work(system, lost, block=None):
    """node-hours since the last scheduled checkpoint and since the start"""
    n, age = lost.nodes.values.astype(float), np.maximum(lost.S.values - lost.a.values, 0).astype(float)
    if system == "marconi100":
        write, every = 96., 16. if block in (153, 154) else np.inf                  # best interval before each block; none is best from block 155 on
        if every == np.inf:
            return n * age / 3600, n * age / 3600
    else:
        memory, per_link, link, total, every = STORE[system]
        write = .3 * memory * n / np.minimum(link * np.ceil(np.maximum(n, 1) / per_link), total)
    return n * (age - np.floor(np.maximum(age - write, 0) / (3600 * every)) * 3600 * every) / 3600, n * age / 3600


def account(system, lost, failed, units, jobs, hours, block=None):
    """lost: jobs of one part of the period; failed: unit and time from which it is drained; jobs: unit -> start, end, nodes on the unit"""
    d, at = 3600. * hours, {u: np.sort(g.t.values.astype(float)) for u, g in failed.groupby("unit")}
    a, inc, t = lost.a.values.astype(float), lost.inc.values, np.sort(failed.t.values.astype(float))
    avoided = np.array([u in at and bool(((at[u] >= x - d) & (at[u] < x)).any()) for u, x in zip(lost.unit, a)], bool)
    away = (1 - 1 / units) ** (np.searchsorted(t, a) - np.searchsorted(t, a - d))
    expected = sum(1 - np.prod(away[inc == i]) for i in np.unique(inc))
    some, full = lost_work(system, lost, block)
    rows = pd.DataFrame(dict(inc=inc, job=lost.job.values, avoided=avoided, some=avoided * some, full=avoided * full, all=some))
    per = rows.groupby(["inc", "job"])[["some", "full", "all"]].max().groupby("inc").sum()
    s, hits = per.some.values, rows[rows.avoided].inc.nunique()
    low = gamma.ppf(.05, s.sum() ** 2 / (s ** 2).sum()) * (s ** 2).sum() / s.sum() if s.sum() > 0 else 0.
    displaced = windows = 0
    for u, x in at.items():
        back = x + d
        for i in range(len(x) - 2, -1, -1):
            if x[i + 1] <= x[i] + d:
                back[i] = back[i + 1]                                               # the next failure comes while the unit is still drained
        windows += len(np.unique(back))
        begin, end, size = jobs(u)
        i = np.searchsorted(x, begin, "right") - 1
        ok = (i >= 0) & (begin < x[np.maximum(i, 0)] + d)
        displaced += ((np.minimum(end[ok], back[i[ok]]) - begin[ok]).clip(0) * size[ok]).sum() / 3600
    return dict(alerts=len(t), windows=windows, hits=hits, jobs=rows[rows.avoided].job.nunique(), expected=expected, p=poisson.sf(hits - 1, expected) if hits else 1., saved=s.sum(), low=low,
                saved_nockpt=per.full.sum(), displaced=displaced, incidents=len(per), lost=per["all"].sum())


def by_unit(d):
    d = {u: (g.a.values.astype(float), g.e.values.astype(float), g["size"].values.astype(float)) for u, g in d.groupby("unit")}
    return lambda u: d.get(u, (np.zeros(0),) * 3)


def marconi100():
    lost = read("marconi100_losses")
    rows = pq.read_table(f"{TABLES}/marconi100_job_rows.parquet", columns=["unit", "a", "e"]).to_pandas()
    units = rows.unit.nunique()
    jobs = by_unit(rows.assign(size=1))
    first, last = lost.S.min(), lost.S.max() + 1                                    # inc: incidents of the full list, which has more losses in between
    return lost, lost.S + 600, units, jobs, (first, first + .6 * (last - first), last)


def stampede():
    lost, meta = read("stampede_losses").sort_values("S", kind="stable").drop_duplicates("job"), json.load(open(f"{TABLES}/stampede_meta.json"))
    lost["inc"] = incidents(lost.S.values)
    rows = pq.read_table(HOSTS, columns=["jid", "host", "a", "e"]).to_pandas().drop_duplicates(["jid", "host"])
    return lost, lost.E, meta["n_units"], by_unit(rows.rename(columns={"host": "unit"}).assign(size=1)), (meta["t0"], meta["cut"], meta["t1"])


def table(system, origin):
    d = pd.concat([pd.read_csv(f, usecols=["COBALT_JOBID", "LOCATION", "START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED"], dtype=str)
                   for f in sorted(glob.glob(f"{RAW}/**/ANL-ALCF-DJC-{system}_*.csv.gz", recursive=True))], ignore_index=True).dropna(subset=["START_TIMESTAMP", "END_TIMESTAMP", "LOCATION"])
    for k, c in (("a", "START_TIMESTAMP"), ("e", "END_TIMESTAMP")):
        d[k] = (pd.to_datetime(d[c], format="ISO8601") - pd.Timestamp(origin)).dt.total_seconds()
    return d.assign(nodes=d.NODES_USED.astype(float)).drop_duplicates("COBALT_JOBID")


def theta():
    lost, meta, j = read("theta_losses"), json.load(open(f"{TABLES}/theta_meta.json")), table("THETA", "1970-01-01")
    lost["inc"] = incidents(lost.S.values)
    who, lo, hi = [], [], []
    for k, text in enumerate(j.LOCATION):
        parts = text.split(",")
        for p in parts[:-1] if len(text) >= 2047 else parts:                        # the last entry of a cut list can itself be cut
            x = p.split("-")
            who.append(k), lo.append(int(x[0])), hi.append(int(x[-1]))
    who, lo, hi, a, e = np.array(who, np.int32), np.array(lo, np.int32), np.array(hi, np.int32), j.a.values, j.e.values

    @lru_cache(None)
    def on(u):
        return np.unique(who[(lo <= u) & (u <= hi)]).astype(np.int32)

    def jobs(u):
        return a[on(u)], e[on(u)], np.ones(len(on(u)))
    return lost, lost.E, meta["n_units"], jobs, (meta["t0"], meta["cut"], meta["t1"])


def mira():
    lost, meta, j = read("mira_losses").sort_values("S", kind="stable"), json.load(open(f"{TABLES}/mira_meta.json")), table("MIRA", "2013-01-01")
    lost["inc"] = incidents(lost.S.values)
    ledger = pd.read_csv(f"{RESULTS}/ledger/mira_jobs.csv").sort_values("loss_utc", kind="stable")
    records, seen = set(ledger.event_record), defaultdict(Counter)
    place = {}
    for f in sorted(glob.glob(f"{EVENTS}/ANL-ALCF-RE-MIRA_*.parquet")):
        if f.endswith("_msg.parquet"):
            continue
        for b in pq.ParquetFile(f).iter_batches(2_000_000, columns=["RECID", "BLOCK", "LOCATION"]):
            b = b.to_pandas()
            b["mid"] = b.LOCATION.astype(object).str.slice(0, 6)
            b = b[b.mid.str.fullmatch(r"R[0-9A-F]{2}-M[01]", na=False)]
            place.update(b[b.RECID.isin(records)].set_index("RECID").mid)
            for (p, m), n in b.groupby(["BLOCK", "mid"], observed=True).size().items():
                seen[str(p).strip()][m] += n
    # midplanes of a partition: those that report events under its name; if some are silent, the box between the two corners of the name
    corner = lambda name: re.match(r"^MIR-([0-9A-F]{4})[0-9A-F]-([0-9A-F]{4})[0-9A-F]-(?:.*-)?(\d+)$", name)
    grid = lambda text: tuple(int(c, 16) // 4 for c in text)
    counts = defaultdict(Counter)
    for p, c in seen.items():
        if corner(p) and corner(p)[3] == "512":
            counts[grid(corner(p)[1])].update(c)
    at = {g: c.most_common(1)[0][0] for g, c in counts.items()}                     # coordinates of a midplane -> its place
    assert len(at) == 96 == len(set(at.values())), (len(at), len(set(at.values())))

    def midplanes(name):
        size = int(name.rsplit("-", 1)[1]) // 512 if name.rsplit("-", 1)[-1].isdigit() else 0
        found = {m for m, n in seen.get(name, {}).items()}
        if len(found) == size:
            return found, "events"
        m = re.match(r"^MIR-R(\w)(\w)-R(\w)(\w)-\d+$", name)                         # the name gives the first and the last rack
        if m and m[1] == m[3]:
            return {f"R{m[1]}{x:X}-M{y}" for x in range(int(m[2], 16), int(m[4], 16) + 1) for y in (0, 1)}, "racks"
        m = corner(name)
        if m:
            axes = [[(f + i) % n for i in range((l - f) % n + 1)] for f, l, n in zip(grid(m[1]), grid(m[2]), (2, 3, 4, 4))]
            box = {at[(w, x, y, z)] for w in axes[0] for x in axes[1] for y in axes[2] for z in axes[3]}
            if len(box) == size and found <= box:
                return box, "box"
        return found, "events, not complete"
    names = {n: midplanes(n) for n in j.LOCATION.str.strip().unique()}
    how = pd.Series([names[n.strip()][1] for n in j.LOCATION]).value_counts()
    print("Mira, how the midplanes of the jobs were found:", how.to_dict())
    stored = pd.read_csv(f"{RESULTS}/checks/mira_partitions.csv").set_index("partition").list.map(lambda x: set(str(x).split()))
    print("partitions with other midplanes than in the stored table:", [n for n in names if n in stored.index and stored[n] != names[n][0]], "not in it:", [n for n in names if n not in stored.index])
    on = defaultdict(list)
    for a, e, n, name in zip(j.a, j.e, j.nodes, j.LOCATION.str.strip()):
        for m in names[name][0]:
            on[m].append((a, e, min(n / len(names[name][0]), 512)))
    on = {m: np.array(v).T for m, v in on.items()}
    assert len(ledger) == len(lost) and np.allclose((pd.to_datetime(ledger.loss_utc) - pd.Timestamp("2013-01-01")).dt.total_seconds().values, lost.S.values, atol=1.01)
    jobs = lambda u: on[u]
    jobs.midplane = np.array([str(b)[:6] for b in np.load(f"{EVENTS}/warn.npz")["boards"]])       # number of a node board in the stored tables -> its midplane
    assert (ledger.event_record.map(place).values == jobs.midplane[lost.unit.values]).all()
    lost["unit"] = ledger.event_record.map(place).values
    return lost, lost.E, len(at), jobs, (meta["t0"], meta["cut"], meta["t1"])


def notifications(t):
    """a message covers all warnings of the hour after it"""
    t, n, i = np.sort(t), 0, 0
    while i < len(t):
        n, i = n + 1, np.searchsorted(t, t[i] + 3600)
    return n


def choices(accounts):
    """accounts: name -> account; the best ones that pass test 1, and those that pass both tests"""
    first = {k: r for k, r in accounts.items() if r["hits"] and r["p"] < .05 / len(accounts)}
    both = {k: r for k, r in first.items() if r["low"] > r["displaced"]}
    return {n: {k for k, r in x.items() if r["hits"] == max(y["hits"] for y in x.values())} or {"none"} for n, x in (("test 1", first), ("both", both))}


def compare(label, mine, stored, columns, prefix=""):
    """counts the numbers that differ by more than one millionth"""
    for c in columns:
        x, y = float(mine[c]), float(stored[prefix + c])
        count["numbers"] += 1
        if abs(x - y) > 1e-6 * max(1, abs(y)):
            count["different"] += 1
            largest[c] = max(largest[c], abs(x - y) / max(abs(y), 1e-9))
            examples.append(f"{label} {c}: {x:.7g} here, {y:.7g} stored")


def agree(label, picks, stored, accounts, later):
    """the choice and, for a chosen warning, its accounts in both parts of the period; stored: rows of one budget"""
    for r in stored.itertuples():
        count["choices"] += 1
        if r.pick not in picks[r.standard]:
            count["other choice"] += 1
            examples.append(f"{label} {r.standard}: {picks[r.standard]} here, {r.pick} stored")
        elif r.pick != "none":
            compare(f"{label} {r.standard} selection", accounts[r.pick], r._asdict(), ("hits", "expected", "p", "saved", "low", "displaced"), "sel_")
            compare(f"{label} {r.standard} later", later(r.pick), r._asdict(), ("hits", "expected", "p", "saved", "low", "displaced"), "later_")


def report(after):
    """prints the comparison with the first program and keeps its counts"""
    summary.append(dict(system=name, after=after, choices=count["choices"], other_choices=count["other choice"], numbers=count["numbers"], different=count["different"],
                        largest=max(largest.values(), default=0.), quantities=" ".join(sorted(largest))))
    print(*summary[-1].values(), *examples[:12], sep="\n  ", flush=True)


rows, summary = [], []
for name, system in (("m100", marconi100), ("stampede", stampede), ("theta", theta), ("mira", mira)):
    if sys.argv[7:] and name not in sys.argv[7:]:
        continue
    count, largest, examples = Counter(), Counter(), []
    lost, since, units, jobs, (first, cut, last) = system()
    part = lambda d, k, lo, hi: d[(d[k] >= lo) & (d[k] < hi)]
    stored = pd.read_csv(f"{RESULTS}/anyunit/r1_{name}_quarantine.csv").set_index(["hours", "period"])
    lists = [("failure", lost, since)]
    if name == "stampede":                                                          # several hosts of a job can fall silent together: drain all of them instead of one
        every = read("stampede_losses")
        every["inc"] = every.job.map(lost.set_index("job").inc)
        lists.append(("failure, all hosts", every, every.E))
    for hours in HOURS:                                                             # drained after a failure
        for period, lo, hi, early in (("selection", first, cut, 0), ("later", cut, last, WEEK)):
            for after, L, t in lists:
                failed = pd.DataFrame(dict(unit=L.unit.values, t=t.values.astype(float)))
                r = account(system.__name__, part(L, "S", lo, hi), part(failed, "t", lo - early, hi), units, jobs, hours)
                rows.append(dict(system=name, after=after, hours=hours, period=period, **r))
                if after == "failure":
                    compare(f"failure {hours} h {period}", r, stored.loc[(hours, period)], r)
    report("failure")

    count, largest, examples = Counter(), Counter(), []                             # drained after a warning
    chosen = pd.read_csv(f"{RESULTS}/anyunit/r1_{name}_choice.csv")
    chosen["pick"] = chosen.pick.fillna("none")
    if name in ("theta", "mira"):
        w = read(f"{name}_alerts")[["rule", "t", "unit"]]
        if name == "mira":
            w["unit"] = jobs.midplane[w.unit.values]
        rules, days = {str(k): g for k, g in w.groupby("rule", observed=True)}, (cut - first) / 86400
        rate = {k: notifications(part(g, "t", first, cut).t.values) / days for k, g in rules.items()}
        for hours in HOURS:
            r = {k: account(name, part(lost, "S", first, cut), part(g, "t", first, cut), units, jobs, hours) for k, g in rules.items() if 0 < rate[k] <= 5}
            old = pd.read_csv(f"{RESULTS}/anyunit/r1_{name}_rules_{hours}h.csv", index_col=0)
            assert set(old.index) == set(r), (len(old), len(r))
            for k, x in r.items():
                compare(f"{k} {hours} h", x, old.loc[k], x)
                rows.append(dict(system=name, after=k, hours=hours, period="selection", **x))
            for b, g in chosen[chosen.hours == hours].groupby("budget"):
                own = {k: x for k, x in r.items() if rate[k] <= b}
                assert (g.candidates == len(own)).all()
                agree(f"{hours} h budget {b}", choices(own), g, own, lambda k: account(name, part(lost, "S", cut, last), part(rules[k], "t", cut - WEEK, last), units, jobs, hours))
    elif name == "stampede":
        w = read("stampede_alerts")
        start = json.load(open(f"{TABLES}/stampede_meta.json"))["start"]
        w = {k: g for k, g in w.groupby(["part", "seed", "budget", "model"], observed=True)}
        for hours in HOURS:
            old = pd.read_csv(f"{RESULTS}/anyunit/r1_{name}_rules_{hours}h.csv", index_col=0)
            for (seed, b), g in chosen[chosen.hours == hours].groupby(["seed", "budget"]):
                r = {m: account(name, part(lost, "S", start, cut), w["cand", seed, b, m], units, jobs, hours) for m in ("usage", "job", "both")}
                for m, x in r.items():
                    compare(f"{seed} {b} {m} {hours} h", x, old.loc[f"{seed}|{b:g}|{m}"], x)
                    rows.append(dict(system=name, after=f"{m}, seed {seed}, budget {b:g}", hours=hours, period="selection", **x))
                agree(f"{hours} h seed {seed} budget {b}", choices(r), g.assign(pick=g.pick.str.split("|").str[-1]), r, lambda m: account(name, part(lost, "S", cut, last), w["later", seed, b, m], units, jobs, hours))
    else:
        scored = int(round(read("marconi100_blocks").units.mean()))
        for seed in (0, 1, 2):
            w = {k: g for k, g in read(f"marconi100_alerts_seed{seed}")[["fold", "part", "budget", "set", "t", "unit"]].groupby(["budget", "set", "part", "fold"], observed=True)}
            none = pd.DataFrame(dict(t=np.zeros(0), unit=np.zeros(0, int)))
            for hours in HOURS:
                for (block, b), g in chosen[(chosen.hours == hours) & (chosen.seed == seed)].groupby(["fold", "budget"]):
                    # warnings before the block, each from a model that had not seen the time: blocks 152 and block-1 from the validation parts, the others from the tests
                    own = {m: pd.concat([w.get((b, m, "v", f), none) for f in sorted({153, block})] + [w.get((b, m, "t", f), none) for f in range(153, block - 1)]) for m in "ABC"}
                    r = {m: account("marconi100", lost[(lost.block >= 152) & (lost.block < block)], x, scored, jobs, hours, block) for m, x in own.items()}
                    rows += [dict(system=name, after=f"{m}, seed {seed}, budget {b:g}, block {block}", hours=hours, period="selection", **x) for m, x in r.items()]
                    agree(f"{hours} h seed {seed} block {block} budget {b}", choices(r), g, r, lambda m: account("marconi100", lost[lost.block == block], w.get((b, m, "t", block), none), scored, jobs, hours, block))
    report("warning")
pd.DataFrame(rows).to_csv(OUT, index=False)
pd.DataFrame(summary).to_csv(OUT.replace(".csv", "_summary.csv"), index=False)
