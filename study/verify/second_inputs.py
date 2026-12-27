"""The inputs of the learned models of Mira and Theta a second time, from their description in the paper (Appendix "Inputs of the predictors
and when they exist").

A row is a unit with a job at a full hour: a node board on Mira, a blade on Theta. For a sample of rows, every input is computed with a plain
query on the events and the job table and compared with the value that the first program gave to the models (code/an1_input_rows.py). The
sample holds random rows and all rows 15 to 90 minutes before a loss.

usage: second_inputs.py mira|theta ROWS.parquet RAW RESULTS OUT.csv
RAW: folder with the event and job tables made from the public files (/tmp/alcf/red)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SYSTEM, ROWS, RAW, RESULTS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
first, meta = pd.read_parquet(ROWS), json.loads(ROWS.with_suffix(".json").read_text())
base = meta["base"]                                                            # time of hour 0


def mira():
    """events that name a node board and jobs with their midplanes; seconds since 1 January 2013"""
    zero, parts, names, messages = pd.Timestamp("2013-01-01"), [], {}, {}
    for f in sorted(RAW.glob("ANL-ALCF-RE-MIRA_*[0-9].parquet")):
        for batch in pq.ParquetFile(f).iter_batches(1_000_000, columns=["SEVERITY", "LOCATION", "MSG_ID", "t"]):
            d = batch.to_pandas()
            severity = d.SEVERITY.str.strip()
            d = d[severity.isin(["WARN", "FATAL"])].assign(fatal=severity == "FATAL")
            board = d.LOCATION.str.extract(r"^(R[0-9A-F]{2}-M[01]-N\d\d)(?:-|$)")[0]
            d, board = d[board.notna()], board[board.notna()]
            parts.append((((d.t - zero) / pd.Timedelta(seconds=1)).to_numpy(), board.map(lambda x: names.setdefault(x, len(names))).to_numpy("i4"),
                          d.MSG_ID.map(lambda x: messages.setdefault(x, len(messages))).to_numpy("i4"), d.fatal.to_numpy(bool)))
    t, unit, message, fatal = (np.concatenate(x) for x in zip(*parts))
    number = np.full(len(names), -1)
    for i, name in enumerate(meta["units"]):
        number[names[name]] = i
    middle, racks = [x[:6] for x in meta["units"]], [x[:3] for x in meta["units"]]
    jobs = pd.read_parquet(RAW / "jobs.parquet").dropna(subset=["START_TIMESTAMP", "END_TIMESTAMP"])
    places = pd.read_csv(RESULTS / "checks/mira_partitions.csv").set_index("partition").list.str.split()
    jobs = pd.DataFrame({"a": (jobs.START_TIMESTAMP - zero) / pd.Timedelta(seconds=1), "e": (jobs.END_TIMESTAMP - zero) / pd.Timedelta(seconds=1),
                         "nodes": jobs.NODES_USED, "requested": jobs.WALLTIME_SECONDS, "place": jobs.LOCATION.map(places)}).dropna(subset=["place"])
    jobs = jobs.explode("place").assign(parts=1)
    return t, number[unit], message, fatal, list(messages), middle, racks, jobs, middle


def theta():
    """messages of a node or its network interface and jobs with their blades; seconds since 1970"""
    e = pd.read_parquet(RAW / "theta_node.parquet", columns=["nid", "t", "key", "fatal"])
    e = e[(e.nid >= 0) & (e.nid < 4608)]
    unit, messages = e.nid.to_numpy() // 4, list(e.key.cat.categories)
    j, rows = pd.read_parquet(RAW / "theta_jobs.parquet").dropna(subset=["LOCATION"]), []
    for a, end, nodes, requested, where in zip(j.a, j.e, j.NODES_USED, j.WALLTIME_SECONDS, j.LOCATION):
        blades = {}                                                            # blade -> parts of the node list ("0-3,8") that name it
        for part in where.split(","):
            low, _, high = part.partition("-")
            if low.strip().isdigit() and (high or low).strip().isdigit():
                for b in range(int(low) // 4, int(high or low) // 4 + 1):
                    blades[b] = blades.get(b, 0) + 1
        rows += [(a, end, nodes, requested, b, n) for b, n in blades.items()]
    jobs = pd.DataFrame(rows, columns=["a", "e", "nodes", "requested", "place", "parts"])
    units = range(1152)
    return e.t.to_numpy(float), unit, e.key.cat.codes.to_numpy(), e.fatal.to_numpy() > 0, messages, [b // 16 for b in units], [b // 48 for b in units], jobs, list(units)


t, unit, message, fatal, names, middle, rack, jobs, holder = {"mira": mira, "theta": theta}[SYSTEM]()
middle, rack = np.unique(middle, return_inverse=True)[1], np.unique(rack, return_inverse=True)[1]
hour = np.floor((t - base) / 3600)                                             # an event counts from the full hour that follows it
early = pd.Series(message[~fatal & (hour < meta["c30"]) & (hour >= 0)]).value_counts()
limit, chosen = early.iloc[29], [early.get(names.index(m), 0) for m in meta["messages"]]
print(SYSTEM, "events", len(t), "fatal", int(fatal.sum()), "| the 30 most frequent messages of the first 30% of the period:",
      "the same" if len(set(meta["messages"])) == 30 and min(chosen) >= limit else "others", f"(the last one has {limit} records, {int((early == limit).sum())} with this number)")
wanted = [names.index(m) for m in meta["messages"]]                            # in the order of the first program

order = np.lexsort((t, rack[unit]))
t, unit, message, fatal, hour = t[order], unit[order], message[order], fatal[order], hour[order]
start = np.searchsorted(rack[unit], np.arange(rack.max() + 2))
at_place = {p: g.sort_values("a", kind="stable") for p, g in jobs.groupby("place")}


def inputs(h, u):
    out, now, g = {}, base + h * 3600, at_place[holder[u]]
    on = g[(g.a <= now) & (g.e >= now)].iloc[-1]                                # of several jobs the one that started last
    out.update(elapsed=(now - on.a) / 3600, nodes=on.nodes, wall=on.requested / 3600, left=on.requested / 3600 - (now - on.a) / 3600,
               starts24=g.parts[(g.a >= now - 86400) & (g.a < now)].sum())
    s = slice(start[rack[u]], start[rack[u] + 1])
    before = hour[s] < h
    H, U, F, M = hour[s][before], unit[s][before], fatal[s][before], message[s][before]
    near = {"unit": U == u, "mid": middle[U] == middle[u], "rack": np.ones(len(U), bool)}
    for k, own in near.items():
        for w in (1, 6, 24, 168):
            out[f"w_{k}_{w}"] = (own & ~F & (H >= h - w)).sum()
        for w in (24, 168, 720, 8760):
            out[f"f_{k}_{w}"] = (own & F & (H >= h - w)).sum()
        last = H[own & F]
        out[f"since_f_{k}"] = h - last.max() if len(last) else 99999
    last = H[near["unit"] & ~F]
    out["since_w"] = h - last.max() if len(last) else 99999
    for i, m in enumerate(wanted):
        for w in (1, 24):
            out[f"m{i}_{w}h"] = (near["unit"] & ~F & (M == m) & (H >= h - w)).sum()
    return out


second = pd.DataFrame([inputs(h, u) for h, u in zip(first.hour, first.unit)])
rows = []
for c in [c for c in first.columns if c not in ("hour", "unit", "before_loss")]:
    a, b = first[c].to_numpy(float), second[c].to_numpy(float)
    differs = np.abs(a - b) > 1e-5 * np.maximum(np.abs(b), 1)                   # the first program keeps 32-bit numbers
    rows.append(dict(system=SYSTEM, input=c, rows=len(a), before_loss=int(first.before_loss.sum()), not_zero=int((b != 0).sum()), different=int(differs.sum()),
                     largest_difference=float(np.abs(a - b).max())))
T = pd.DataFrame(rows)
old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
pd.concat([old[old.system != SYSTEM] if len(old) else old, T], ignore_index=True).to_csv(OUT, index=False)
print(len(T), "inputs,", len(first), "rows,", len(first) * len(T), "values,", int(T.different.sum()), "different")
print(T[T.different > 0].to_string() if (T.different > 0).any() else "")
