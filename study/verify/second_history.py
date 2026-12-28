"""Second program for the ranking of units by their failure history (supplement, "Help for the next job"; addendum T), written from the text of the plan. It does not use the first program or the library.

Once a week every unit gets a score: the number of its earlier losses, each weighted by exp(-age / tau). A loss counts if the unit had none in the 24 hours before it. The first program recomputes the
score each week and ranks all units; this one carries the score along from week to week and compares each failing unit with all others. Equal scores count one half, and the places of the top 5% are
shared out equally among units with equal scores. The plan asks for intervals from resampled incidents, while the first program resamples weeks; this program computes both.

usage: second_history.py TABLES STORED.csv OUT.csv     STORED: results/netop/x5_history.csv"""
import json
import sys

import numpy as np
import pandas as pd

TABLES, STORED, OUT = sys.argv[1:4]
DAY, WEEK, TAUS, SHARE, DRAWS = 86400., 7 * 86400., (7, 30, 90, 365, np.inf), .05, 2000
read = lambda name: pd.read_parquet(f"{TABLES}/{name}.parquet")


def period(system):
    """begin, end and the moment that separates the first 60% from the rest; number of units"""
    if system == "m100":
        b = read("marconi100_blocks")
        t0, t1 = b.start.min(), b.stop.max()
        return t0, t1, t0 + .6 * (t1 - t0), 846
    m = json.load(open(f"{TABLES}/{system}_meta.json"))
    if system == "stampede":                                                        # hosts in the job records; the meta file counts only hosts with alerts
        units = max(read("stampede_losses").unit.max(), read("stampede_alerts").unit.max()) + 1
    else:
        units = m["n_units"]
    return m["t0"], m["t1"], m["cut"], int(units)


def losses(system):
    name = {"m100": "marconi100"}.get(system, system)
    out = {"jobs": read(f"{name}_losses").rename(columns={"S": "t"})}
    if system == "m100":
        out["lost_nodes"] = read("marconi100_lost_node_jobs").drop_duplicates("event").rename(columns={"S": "t"})
    if system != "stampede":
        out["all"] = read(f"{name}_events")
    return out


def fresh(d):
    """True for a loss if its unit had no loss in the 24 hours before it"""
    last, keep = {}, np.zeros(len(d), bool)
    order = np.argsort(d.t.values, kind="stable")
    for i, u, t in zip(order, d.unit.values[order], d.t.values[order]):
        keep[i] = u not in last or t - last[u] >= DAY
        last[u] = t
    return keep


def level(score):
    """scores on a logarithmic scale without the last digits: two units with the same losses must be equal, and with a short tau old losses give scores far below 1e-12"""
    return np.round(np.log(score, where=score > 0, out=np.full(len(score), -np.inf)), 12)


def weekly(t, u, inc, units, t0, t1, tau):
    """one row per failing unit and week: probability to outrank a unit without a loss in that week, and to be in the top 5%"""
    order = np.argsort(t, kind="stable")
    t, u, inc = t[order], u[order], inc[order]
    keep_factor = lambda dt: np.exp(-dt / DAY / tau) if np.isfinite(tau) else 1.
    score, now, i, places, rows = np.zeros(units), t0 - 10 * 366 * DAY, 0, int(round(SHARE * units)), []
    for w in np.arange(t0 + 90 * DAY, t1, WEEK):
        score *= keep_factor(w - now)
        now = w
        while i < len(t) and t[i] < w:
            score[u[i]] += keep_factor(w - t[i])
            i += 1
        j = i
        hit = {}
        while j < len(t) and t[j] < min(w + WEEK, t1):
            hit.setdefault(u[j], []).append(inc[j])
            j += 1
        if not hit:
            continue
        r = level(score)
        quiet = np.sort(np.delete(r, list(hit)))
        whole = np.sort(r)
        for unit, names in hit.items():
            below, upto = np.searchsorted(quiet, r[unit], "left"), np.searchsorted(quiet, r[unit], "right")
            above = units - np.searchsorted(whole, r[unit], "right")
            same = np.searchsorted(whole, r[unit], "right") - np.searchsorted(whole, r[unit], "left")
            rows.append((w, unit, (below + upto) / 2 / len(quiet) if len(quiet) else np.nan, min(max((places - above) / same, 0), 1), len(names), names[0]))
    return pd.DataFrame(rows, columns="week unit rank top losses inc".split())


def bound(lost, t, u, units, t0, tau):
    """share of the lost work of jobs all of whose failing units were in the top 5% at the last ranking before the job started"""
    places, work, gain, n = int(round(SHARE * units)), 0., [], 0
    for _, g in lost.groupby("job"):
        a, n = g.a.values[0], n + 1
        at = max(t0, a - (a - t0) % WEEK)
        past = t < at
        s = np.zeros(units)
        np.add.at(s, u[past], np.exp(-(at - t[past]) / DAY / tau) if np.isfinite(tau) else 1.)
        s = level(s)
        p = min(min(max((places - (s > s[k]).sum()) / (s == s[k]).sum(), 0), 1) for k in g.unit.values.astype(int))
        w = max(g.t.min() - a, 0) / 3600 * g.nodes.values[0]
        work += w
        gain.append(p * w)
    return n, sum(gain) / work, max(gain) / work


stored = pd.read_csv(STORED).set_index(["system", "losses"])
rng, out = np.random.default_rng(11), []
for system in ("m100", "mira", "theta", "stampede"):
    t0, t1, cut, units = period(system)
    sets = losses(system)
    names = {x: i for i, x in enumerate(sorted(set().union(*[set(d.unit.astype(int)) for d in sets.values()])))}
    for kind, d in sets.items():
        d = d.assign(unit=[names[int(x)] for x in d.unit], inc=d.job.values if "a" in d else np.arange(len(d)))
        k = d[fresh(d)]
        t, u = k.t.values.astype(float), k.unit.values.astype(int)
        tables = {tau: weekly(t, u, k.inc.values, units, t0, t1, tau) for tau in TAUS}
        early = {tau: x[x.week < cut]["rank"].mean() for tau, x in tables.items()}
        tau = max(early, key=early.get)
        x = tables[tau]
        x = x[x.week >= cut]
        auc, top = x["rank"].mean(), (x.top * x.losses).sum() / x.losses.sum()

        def interval(by):                                                          # a week in which every unit failed has no AUROC
            g = x.assign(hits=x.top * x.losses).groupby(by).agg(r=("rank", "sum"), n=("rank", "count"), h=("hits", "sum"), k=("losses", "sum")).values
            b = np.array([g[rng.integers(0, len(g), len(g))].sum(0) for _ in range(DRAWS)])
            return [*np.quantile(b[:, 0] / b[:, 1], (.025, .975)), *np.quantile(b[:, 2] / b[:, 3], (.025, .975))]

        row = dict(system=system, losses=kind, units=units, tau_days=tau, losses_later=int(x.losses.sum()), auc=auc, top5=top)
        row.update(zip("auc_lo auc_hi top5_lo top5_hi".split(), interval("inc")))
        row.update(zip("auc_lo_week auc_hi_week top5_lo_week top5_hi_week".split(), interval("week")))
        if "a" in d:
            n, share, largest = bound(d[(d.t >= cut) & d.a.notna()], t, u, units, t0, tau)
            row.update(jobs_later=n, avoidable=share, largest_share=largest)
        old = stored.loc[(system, kind)]
        both = [c for c in ("tau_days", "losses_later", "auc", "top5", "jobs_later", "avoidable", "largest_share") if c in row]
        row["largest_difference"] = max(0. if row[c] == old[c] else abs(row[c] - old[c]) for c in both)
        out.append(row)
        print(f"{system:9s}{kind:11s} tau {tau:5}  losses {row['losses_later']:5d}  AUROC {auc:.4f} ({row['auc_lo']:.3f} to {row['auc_hi']:.3f}; by week {row['auc_lo_week']:.3f} to {row['auc_hi_week']:.3f})  "
              f"top 5% {top:.4f} ({row['top5_lo']:.3f} to {row['top5_hi']:.3f})  bound {row.get('avoidable', np.nan):.4f}  largest difference to the first program {row['largest_difference']:.1e}", flush=True)
pd.DataFrame(out).to_csv(OUT, index=False)
