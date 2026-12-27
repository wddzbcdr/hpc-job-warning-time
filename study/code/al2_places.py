"""Do two jobs ever hold the same place at the same time? On Mira, Intrepid and Theta a job has its nodes for itself, so a wrong place of a job shows up as a
place that two jobs hold together. Mira is counted with the midplanes of al1_mira_partitions.py and with those of the first version of the program (addendum AD).

For Mira the program also counts the warnings of our rules that belong to another job than before.

usage: al2_places.py MIRA_RAW THETA_RAW PARTITIONS.csv TABLES OUT.csv
RAW folders hold the public job tables ANL-ALCF-DJC-*.csv.gz; TABLES is data/tables (warnings of Mira, places of the jobs of Intrepid)"""
import glob
import sys

import numpy as np
import pandas as pd

MIRA, THETA, PARTITIONS, TABLES, OUT = sys.argv[1:6]


def table(folder, system):
    d = pd.concat([pd.read_csv(f, usecols=["COBALT_JOBID", "START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED", "LOCATION"], dtype=str)
                   for f in sorted(glob.glob(f"{folder}/ANL-ALCF-DJC-{system.upper()}_*.csv.gz"))], ignore_index=True)
    d = d.dropna(subset=["START_TIMESTAMP", "END_TIMESTAMP", "LOCATION"]).drop_duplicates("COBALT_JOBID").reset_index(drop=True)
    for k, c in (("a", "START_TIMESTAMP"), ("e", "END_TIMESTAMP")):
        d[k] = (pd.to_datetime(d[c], format="ISO8601") - pd.Timestamp("2010-01-01")).dt.total_seconds()
    d["nodes"] = d.NODES_USED.astype(float)
    return d[d.e > d.a].reset_index(drop=True)


def together(jobs, places, number):
    """jobs: a, e; places(i): the places of job i as numbers below `number`. A case is a job that starts on a place more than a minute before the job there
    has ended"""
    a, e = jobs.a.values, jobs.e.values
    last, who = np.full(number, -np.inf), np.full(number, -1)          # latest end so far on every place, and its job
    twice = held = 0.0
    cases, pairs, count, placed = 0, set(), 0, 0
    for i in np.argsort(a, kind="stable"):
        p = places(i)
        if not len(p):
            continue
        both = np.clip(np.minimum(last[p], e[i]) - a[i], 0, None)
        twice, held, count, placed = twice + both.sum(), held + len(p) * (e[i] - a[i]), count + len(p), placed + 1
        if both.max() > 60:
            q = p[both > 60]
            cases += len(q)
            pairs.update((int(i), int(k)) for k in np.unique(who[q]))
        q = p[last[p] < e[i]]
        last[q], who[q] = e[i], i
    return dict(jobs=len(jobs), jobs_with_place=placed, places_held=count, share_of_time_held_twice=round(twice / held, 6), cases=cases, pairs_of_jobs=len(pairs))


def by_name(jobs, lists):
    """places of every job from a dictionary: partition to names of midplanes"""
    names = sorted({m for x in jobs.LOCATION.unique() for m in lists[x]})
    number = {m: k for k, m in enumerate(names)}
    index = {x: np.array([number[m] for m in lists[x]], int) for x in jobs.LOCATION.unique()}
    where = jobs.LOCATION.values
    return together(jobs, lambda i: index[where[i]], len(names))


def holder(jobs, lists, midplane, t):
    """job that holds a midplane at time t: the last one that started, if it has not ended; -1 without a job"""
    out = np.full(len(t), -1)
    by = {}
    for x, i in jobs.groupby("LOCATION").indices.items():
        for m in lists[x]:
            by.setdefault(m, []).append(i)
    for m in np.unique(midplane):
        i = np.concatenate(by[m]) if m in by else np.zeros(0, int)
        i = i[np.argsort(jobs.a.values[i], kind="stable")]
        at = np.flatnonzero(midplane == m)
        k = np.searchsorted(jobs.a.values[i], t[at], "right") - 1
        for _ in range(200):
            back = k >= 0
            back[back] = jobs.e.values[i[k[back]]] <= t[at][back]
            if not back.any():
                break
            k[back] -= 1
        ok = k >= 0
        ok[ok] = jobs.e.values[i[k[ok]]] > t[at][ok]                       # still running
        out[at[ok]] = i[k[ok]]
    return out


rows = []
J = table(MIRA, "mira")
P = pd.read_csv(PARTITIONS, keep_default_na=False).set_index("partition")
new, old = P["list"].str.split().to_dict(), P["before"].str.split().to_dict()
J = J[J.LOCATION != "UNKNOWN"].reset_index(drop=True)
rows.append(dict(system="mira", version="first", **by_name(J, old)))
rows.append(dict(system="mira", version="corrected", **by_name(J, new)))
w = (J.e - J.a) * J.nodes
other = np.array([old[x] != new[x] for x in J.LOCATION])
rows[1].update(jobs_with_other_places=int(other.sum()), share_of_node_hours=round(w[other].sum() / w.sum(), 4))
two = {"R13-M1", "R23-M1"}
more = np.array([bool(set(old[x]) ^ set(new[x]) - two) and not set(old[x]) ^ set(new[x]) <= two for x in J.LOCATION])
rows[1].update(jobs_beyond_the_two_midplanes=int(more.sum()), share_of_node_hours_beyond=round(w[more].sum() / w.sum(), 4))
W = pd.read_parquet(f"{TABLES}/mira_alerts.parquet")
boards = np.load("/tmp/alcf/red/warn.npz")["boards"].astype(str)              # names of our units
at, when = np.array([boards[u][:6] for u in W.unit]), W.t.values + (pd.Timestamp("2013-01-01") - pd.Timestamp("2010-01-01")).total_seconds()
first, now = holder(J, old, at, when), holder(J, new, at, when)
rows[1].update(warnings=len(W), warnings_of_another_job=int((first != now).sum()), warnings_without_a_job_before_only=int(((first < 0) & (now >= 0)).sum()))
I = pd.read_parquet(f"{TABLES}/intrepid_rows.parquet")
I = I.sort_values("job", kind="stable")
first = np.flatnonzero(np.r_[True, np.diff(I.job.values) > 0])
held, I = np.split(I.mp.values, first[1:]), I.iloc[first].reset_index(drop=True)
rows.append(dict(system="intrepid", version="corrected", **together(I, lambda i: held[i], int(max(x.max() for x in held)) + 1)))
T = table(THETA, "theta")
cut = (T.LOCATION.str.len() >= 2048).values                # the public table cuts long lists of nodes; the last number may be incomplete


def nodes(i):
    parts = T.LOCATION.values[i].split(",")
    pieces = [x.partition("-") for x in (parts[:-1] if cut[i] else parts)]
    ends = [sorted((int(a), int(b or a))) for a, _, b in pieces if a.isdigit()]          # some ranges are written in reverse
    return np.concatenate([np.arange(a, b + 1) for a, b in ends] or [np.zeros(0, int)])


rows.append(dict(system="theta", version="corrected", **together(T, nodes, 5000), jobs_with_cut_lists=int(cut.sum())))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
print(R.to_string(index=False))
