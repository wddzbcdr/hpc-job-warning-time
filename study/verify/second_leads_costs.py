"""A second program for four sets of numbers: the delays of the records, the share of incidents that a perfect warning reaches,
the cost of checkpoint schedules with and without warnings, and the precision from which a warning pays for itself.

Written from the text of the paper (Sections 3.2, 3.6, 4.1, 4.3 and 4.8, Appendix "Checkpoint cost"). It uses neither the library
nor the first programs, and compares its numbers with the stored results at the end.

usage: second_leads_costs.py RESULTS TABLES OUT.csv
       RESULTS/ledger/*.csv are the lists of lost jobs, TABLES/*.parquet all jobs"""
import json
import math
import sys

import numpy as np
import pandas as pd

RESULTS, TABLES, OUT = sys.argv[1:4]
NAMES = {"marconi100": "Marconi100", "stampede": "Stampede", "mira": "Mira", "theta": "Theta", "intrepid": "Intrepid"}
# memory per node (GB), nodes per link, link (GB/s), file system (GB/s), copies: the table of inputs in the appendix
INPUTS = {"marconi100": (320, 1, 2, math.inf, 2), "mira": (16, 128, 4, 240, 1), "theta": (208, 1, 1, 172, 1),
          "intrepid": (2, 64, 1.25, 84, 1), "stampede": (32, 1, 1, 150, 1)}
SCHEMES = {"partner": (320, 1, 2, math.inf, 2), "shared": (320, 1, 2, 50, 1), "local": (320, 1, 2, math.inf, 1)}
INTERVALS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 36, 48, math.inf)
LEAD = 0.25                                                                    # warnings come 15 minutes ahead (hours)
rows = []


def note(topic, system, what, first, second, tolerance=1e-9):
    first, second = float(first), float(second)
    same = first == second or abs(first - second) <= tolerance * max(1.0, abs(first))
    rows.append({"topic": topic, "system": system, "quantity": what, "first": first, "second": second, "tolerance": tolerance, "equal": same})


def write_hours(inputs, nodes, share):
    """duration of one checkpoint in hours"""
    memory, per_link, link, disk, copies = inputs
    nodes = np.asarray(nodes, float)
    return copies * share * memory * nodes / np.minimum(link * np.ceil(nodes / per_link), disk) / 3600


def chain(seconds):
    """number of the incident: times at most 30 minutes apart belong together"""
    seconds = np.asarray(seconds, float)
    order = np.argsort(seconds, kind="stable")
    number = np.empty(len(seconds), int)
    number[order] = np.cumsum(np.r_[0, np.diff(seconds[order]) > 1800])
    return number


# ---------------------------------------------------------------- delays and effective lead times, from the lists of lost jobs
def minutes(d, late, early):
    return (pd.to_datetime(d[late]) - pd.to_datetime(d[early])).dt.total_seconds() / 60


clocks = pd.read_csv(f"{RESULTS}/clock/r3_all_systems.csv").set_index("record")
leads = pd.read_csv(f"{RESULTS}/effective/w1_effective_lead.csv").set_index(["system", "clock", "lead"]).reached
for s in ("marconi100", "mira", "theta", "intrepid"):
    d = pd.read_csv(f"{RESULTS}/ledger/" + ("marconi100_node_fail_jobs.csv" if s == "marconi100" else f"{s}_jobs.csv"))
    d = d[d.loss_utc.notna()].copy()
    d["end"] = minutes(d, "recorded_end_utc", "loss_utc")
    if s == "marconi100":
        d["label"] = d.end + d.label_minutes_after_recorded_end
    d["run"] = minutes(d, "loss_utc", "start_utc")
    need = 60 * write_hours(INPUTS[s], d.nodes, 0.3)
    for clock, record in (("end", "end of job"), ("label", "monitoring label")):
        if clock not in d or f"{NAMES[s]}, {record}" not in clocks.index:
            continue
        stored = clocks.loc[f"{NAMES[s]}, {record}"]
        delay = d.dropna(subset=[clock]).groupby("incident")[clock].median()   # an incident counts once, with the median of its jobs
        note("delay", s, f"incidents with a dated {clock}", stored.incidents, len(delay))
        note("delay", s, f"median delay of the {clock} (minutes)", stored["median"], delay.median(), 0.02)      # the lists have whole seconds
        for x in (5, 15, 60):
            note("delay", s, f"share of incidents with the {clock} {x} minutes late or more", stored[f"ge{x}"], (delay >= x).mean(), 0.5 / len(delay))
    for clock, code in ((None, "S"), ("end", "E"), ("label", "L")):
        if clock and clock not in d:
            continue
        for lead in (5, 15, 30, 60):
            # the warning comes `lead` minutes before the clock: it must find the job running and leave time for one checkpoint before the loss
            left = lead - (d[clock] if clock else 0)
            reached = (left <= d.run) & (left >= need)
            key = ({"marconi100": "m100"}.get(s, s), code, lead)
            if key in leads.index:
                note("reached", s, f"share reached {lead} minutes before the {clock or 'loss'}", leads[key], reached.groupby(d.incident).mean().mean(), 0.0015)


# ---------------------------------------------------------------- cost of schedules and warnings, from all jobs
def lost_jobs(s):
    d = pd.read_parquet(f"{TABLES}/" + ("stampede_lost_jobs" if s == "stampede" else f"{s}_losses") + ".parquet")
    d["incident"] = chain(d.E if s == "marconi100" else d.S)                   # Marconi100: by the recorded end, which every lost job has
    return d.sort_values("S", kind="stable").drop_duplicates("job")


def written(jobs, every, inputs, share):
    """node-hours of the scheduled checkpoints: one after every `every` hours of running, none at the end of the job"""
    if math.isinf(every):
        return 0.0
    n = jobs.nodes.to_numpy(float)
    return float((n * write_hours(inputs, n, share) * (np.ceil((jobs.e - jobs.a).to_numpy() / 3600 / every) - 1)).sum())


def safe(lost, every, inputs, share):
    """age of the job (hours) at the last scheduled checkpoint that was finished before the loss"""
    age = (lost.S - lost.a).to_numpy() / 3600
    if math.isinf(every):
        return np.zeros(len(age))
    return every * np.floor(np.maximum(age - write_hours(inputs, lost.nodes, share), 0) / every)


def both(jobs, lost, every, inputs, share):
    age = (lost.S - lost.a).to_numpy() / 3600
    return written(jobs, every, inputs, share), float((lost.nodes.to_numpy(float) * (age - safe(lost, every, inputs, share))).sum())


def cheapest(jobs, lost, inputs, share):
    cost = {h: sum(both(jobs, lost, h, inputs, share)) for h in INTERVALS}
    return min(cost, key=cost.get)


def false_warning(jobs, inputs, share):
    """one checkpoint of a job that is met in proportion to its node-hours"""
    n = jobs.nodes.to_numpy(float)
    weight = n * (jobs.e - jobs.a).to_numpy()
    return float((n * write_hours(inputs, n, share) * weight).sum() / weight.sum())


def saving(lost, every, inputs, share):
    """what a warning 15 minutes ahead saves for each lost job, and whether its checkpoint is finished in time"""
    n, age = lost.nodes.to_numpy(float), (lost.S - lost.a).to_numpy() / 3600
    can = (age > LEAD) & (write_hours(inputs, n, share) <= LEAD)
    return n * np.where(can, np.maximum(age - LEAD - safe(lost, every, inputs, share), 0), 0), can


pays = pd.read_csv(f"{RESULTS}/policies/v8_breakeven.csv").set_index(["share", "system"])
sure = pd.read_csv(f"{RESULTS}/policies/interval_saving.csv").set_index(["system", "share"])
sure_pays = pd.read_csv(f"{RESULTS}/policies/breakeven_interval.csv").set_index(["system", "share"])
for s in ("marconi100", "stampede", "mira", "theta", "intrepid"):
    jobs = pd.read_parquet(f"{TABLES}/{s}_jobs.parquet")
    jobs = jobs[(jobs.nodes > 0) & (jobs.e > jobs.a)]
    lost = lost_jobs(s)
    if s == "marconi100":
        begin, cut = -math.inf, jobs.a.min() + 0.6 * (jobs.e.max() - jobs.a.min())
        block = pd.read_parquet(f"{TABLES}/marconi100_blocks.parquet").set_index("block").start[158]
    else:
        meta = json.load(open(f"{TABLES}/{s}_meta.json"))
        begin, cut = meta["start"] if s == "stampede" else meta["t0"], meta["cut"]
    for share in (0.1, 0.3, 1.0):
        for scheme in SCHEMES if s == "marconi100" else ("partner",):
            inputs = SCHEMES[scheme] if s == "marconi100" else INPUTS[s]
            stored = pd.read_csv(f"{RESULTS}/policies/v6_policies_{share:g}_{scheme}.csv").query("system == @NAMES[@s]").set_index("policy")
            real = lost[lost.S > lost.a]
            first_day = -math.inf if s in ("marconi100", "stampede") else begin  # losses are recorded from here on; earlier jobs would cost checkpoints and lose nothing
            before, after = jobs[(jobs.a >= first_day) & (jobs.a < cut)], jobs[jobs.a >= cut]   # a job belongs to the part of the period in which it starts
            early, late = real[(real.S >= first_day) & (real.S < cut)], real[real.S >= cut]
            used = float((after.nodes.to_numpy(float) * (after.e - after.a).to_numpy() / 3600).sum())
            best = cheapest(before, early, inputs, share)
            label = f"{share:g} of the memory" + (f", {scheme}" if s == "marconi100" else "")
            note("schedule", s, f"best interval, {label} (hours; -1 = none)", -1 if math.isinf(stored.hours.iloc[0]) else stored.hours.iloc[0], -1 if math.isinf(best) else best)
            n, need = late.nodes.to_numpy(float), write_hours(inputs, late.nodes, share)
            wrong = false_warning(after, inputs, share)
            mine = {"no checkpoint": both(after, late, math.inf, inputs, share), "every hour": both(after, late, 1, inputs, share), "best single interval": both(after, late, best, inputs, share)}
            for prefix, every in (("", math.inf), ("best interval + ", best)):
                spent, left = both(after, late, every, inputs, share)
                gain, can = saving(late, every, inputs, share)
                hits = float((n * need)[can].sum())
                mine[prefix + "perfect warnings"] = spent + hits, left - gain.sum()
                for recall, precision in ((0.4, 0.5), (0.4, 0.05), (0.1, 0.5)):
                    mine[f"{prefix}warnings {recall} {precision}"] = spent + recall * hits + recall * len(late) * (1 / precision - 1) * wrong, left - recall * gain.sum()
            assert set(mine) == set(stored.index)
            for policy, (a, b) in mine.items():
                note("schedule", s, f"{policy}, {label}: checkpoints (% of node-hours)", stored.spent[policy], 100 * a / used)
                note("schedule", s, f"{policy}, {label}: lost work (% of node-hours)", stored.lost[policy], 100 * b / used)

            # how sure the saving of the best interval is: incidents drawn again, checkpoints as they are
            if scheme == "partner" and not math.isinf(best):
                age = (late.S - late.a).to_numpy() / 3600
                each = pd.DataFrame({"nothing": n * age, "interval": n * (age - safe(late, best, inputs, share))}).groupby(late.incident.to_numpy()).sum().to_numpy()
                pick = np.random.default_rng(1227).integers(0, len(each), (10000, len(each)))
                some = 1 - (written(after, best, inputs, share) + each[pick, 1].sum(1)) / each[pick, 0].sum(1)
                note("saving", s, f"saving of the best interval, {label}", sure.saving[s, share], 1 - (written(after, best, inputs, share) + each[:, 1].sum()) / each[:, 0].sum())
                note("saving", s, f"incidents, {label}", sure.incidents[s, share], len(each))
                for side, q in (("low", 0.025), ("high", 0.975)):
                    note("saving", s, f"saving of the best interval, {label}: {side} (95%, new draws)", sure[side][s, share], np.quantile(some, q), 0.015)

            # precision that pays, from the data before the later part (Marconi100: before the last test block)
            if s == "marconi100":
                some, seen = lost[lost.S < block], jobs[jobs.a < block]
                every = cheapest(seen, some[some.S > some.a], inputs, share)
                first = pays.loc[(share, f"marconi100 {scheme}")]
            else:
                # Stampede: the selection period; the others: all jobs before the later part (Mira's job records begin 8 days before its event log)
                some, seen = lost[(lost.S >= begin) & (lost.S < cut)], jobs[(jobs.a >= (begin if s == "stampede" else -math.inf)) & (jobs.a < cut)]
                every, first = best, pays.loc[(share, s)]
            price = false_warning(seen, inputs, share)
            for what, h in (("without", math.inf), ("with_schedule", every)):
                gain = pd.Series(saving(some, h, inputs, share)[0]).groupby(some.incident.to_numpy()).mean().to_numpy()
                note("pays", s, f"precision that pays {what.replace('_', ' a ')}, {label} (%)", first[what], 100 * price / gain.mean())
                if scheme == "partner":                                        # incidents drawn again, the price of a checkpoint as it is
                    pick = np.random.default_rng(1228).integers(0, len(gain), (10000, len(gain)))
                    for side, q in (("low", 0.025), ("high", 0.975)):
                        note("pays, limits", s, f"precision that pays {what.replace('_', ' a ')}, {label} (%): {side} (95%, new draws)", sure_pays[f"{what}_{side}"][s, share],
                             np.quantile(100 * price / gain[pick].mean(1), q), 0.03 * sure_pays[f"{what}_{side}"][s, share] / max(1, sure_pays[f"{what}_{side}"][s, share]))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(out.groupby("topic").equal.agg(["size", "sum"]).rename(columns={"size": "numbers", "sum": "equal"}).to_string())
print(out[~out.equal].to_string() if (~out.equal).any() else "no difference")
