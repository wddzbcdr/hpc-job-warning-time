"""Which midplanes a partition of Mira consists of (addendum AD).

The job table of Mira names only the partition of a job. A name such as MIR-04C80-37FB1-512 gives the first and the last coordinate in the five-dimensional
network; it does not say which rack that is, and a middle part such as 0020 or a letter says that the partition leaves out some midplanes between the two.
The events of the hardware log name the partition and the place, so the log itself shows the midplanes of a partition.

1. Coordinate to midplane: from the partitions of 512 nodes (one midplane). A coordinate belongs to the midplane that reported most of the events of its partition.
   The 96 coordinates have to belong to 96 different midplanes.
2. Midplanes of a partition: all coordinates between the first and the last one, if their number is the size of the partition and no event that names the
   partition lies outside them. Otherwise the smallest box of coordinates that holds every midplane whose events name the partition, if the box has the size
   of the partition. Otherwise the racks in the name (MIR-R24-R27-4096).
3. Two records name no partition (UNKNOWN). Each repeats the start, the end and the nodes of another job, under a number that is not in sequence
   (99990001 and 99990002). They are left out.
4. Check: no event of a partition with jobs may lie outside its midplanes, and every other job has to have a place.

The column `before` holds the midplanes that the first version of the program gave to the partition (until 26 December 2026): it took the midplane with most of
the distinct places of warnings and fatal events for a coordinate, gave a partition all midplanes between the two corners, and had no place for names with a
letter. It is kept so that the effect of the correction can be computed (al2_places.py).

usage: al1_mira_partitions.py OUT.csv"""
import glob
import itertools
import re
import sys

import pandas as pd

MIDPLANE = r"^R[0-9A-F]{2}-M[01]$"
parts, pairs = [], []
for f in sorted(glob.glob("/tmp/alcf/red/ANL-ALCF-RE-MIRA_*.parquet")):
    if f.endswith("_msg.parquet"):
        continue
    d = pd.read_parquet(f, columns=["BLOCK", "LOCATION", "SEVERITY"])
    d = d[d.BLOCK.notna() & d.LOCATION.notna()]
    pairs.append(d[d.SEVERITY.isin(["WARN", "FATAL"]) & d.BLOCK.astype(str).str.endswith("-512")][["BLOCK", "LOCATION"]].drop_duplicates())
    parts.append(d.groupby([d.BLOCK.astype(str).rename("partition"), d.LOCATION.astype(str).str[:6].rename("midplane")]).size())
ev = pd.concat(parts).groupby(level=[0, 1]).sum().rename("events").reset_index()
ev = ev[ev.midplane.str.match(MIDPLANE)]


def corners(name):
    m = re.match(r"^MIR-([0-9A-F]{5})-([0-9A-F]{5})-(?:.*-)?(\d+)$", name)
    return ([int(c, 16) // 4 for c in m[1][:4]], [int(c, 16) // 4 for c in m[2][:4]]) if m else None


def size(name):
    m = re.search(r"-(\d+)$", name)
    return int(m[1]) if m else 0


one = ev[ev.partition.str.match(r"^MIR-[0-9A-F]{5}-[0-9A-F]{5}-512$")].copy()
one["coordinate"] = [tuple(corners(p)[0]) for p in one.partition]
t = one.groupby(["coordinate", "midplane"]).events.sum().reset_index().sort_values("events", ascending=False)
t["share"] = t.events / t.groupby("coordinate").events.transform("sum")
t = t.drop_duplicates("coordinate")
place = dict(zip(t.coordinate, t.midplane))
assert len(place) == 96 == len(set(place.values())), "coordinates and midplanes are not one to one"
back = {m: c for c, m in place.items()}
print("coordinates", len(place), "midplanes", len(set(place.values())), "smallest share of the events of a coordinate on its midplane", round(t.share.min(), 3))

jobs = pd.read_parquet("/tmp/alcf/red/jobs.parquet", columns=["START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED", "LOCATION"])
jobs = jobs[jobs.LOCATION.notna() & jobs.START_TIMESTAMP.notna()]
unknown = jobs.LOCATION == "UNKNOWN"
when = ["START_TIMESTAMP", "END_TIMESTAMP", "NODES_USED"]
others = pd.MultiIndex.from_frame(jobs[~unknown][when])
assert others.is_unique and pd.MultiIndex.from_frame(jobs[unknown][when]).isin(others).all()
print("jobs", int((~unknown).sum()), "records without a partition that repeat another job", int(unknown.sum()))
jobs["node_hours"] = (jobs.END_TIMESTAMP - jobs.START_TIMESTAMP).dt.total_seconds().clip(lower=0) / 3600 * jobs.NODES_USED
J = jobs.groupby(jobs.LOCATION.astype(str)).agg(jobs=("NODES_USED", "size"), node_hours=("node_hours", "sum"))
DIMS = (2, 3, 4, 4)
pairs = pd.concat(pairs).drop_duplicates().astype(str)
pairs = pairs[pairs.BLOCK.str.match(r"^MIR-[0-9A-F]{5}-[0-9A-F]{5}-512$") & pairs.LOCATION.str[:6].str.match(MIDPLANE)]
pairs["coordinate"] = [tuple(corners(p)[0]) for p in pairs.BLOCK]
pairs["midplane"] = pairs.LOCATION.str[:6]
place_before = pairs.groupby(["coordinate", "midplane"]).size().reset_index(name="c").sort_values("c", ascending=False).drop_duplicates("coordinate").set_index("coordinate").midplane.to_dict()
print("first version: midplanes with a coordinate", len(set(place_before.values())), "| mistaken", {place[c]: m for c, m in place_before.items() if place[c] != m})


def between(name, place=place):
    c = corners(name)
    if not c:
        return []
    axes = [range(a, b + 1) if b >= a else [*range(a, n), *range(0, b + 1)] for a, b, n in zip(*c, DIMS)]
    return [place[x] for x in itertools.product(*axes) if x in place]


def box(seen):
    cs = [back[m] for m in seen]
    return [place[x] for x in itertools.product(*[sorted({c[k] for c in cs}) for k in range(4)])] if cs else []


rows = []
for name, r in J.iterrows():
    e = ev[ev.partition == name]
    n = size(name) // 512
    by_name, by_events = between(name), box(e.midplane)
    racks = re.match(r"^MIR-R([0-9A-F]{2})-R([0-9A-F]{2})-(\d+)$", name)
    if by_name and len(by_name) == n and e.midplane.isin(by_name).all():
        how, mids = "name", by_name
    elif by_events and len(by_events) == n:
        how, mids = "events", by_events
    elif racks:
        how, mids = "racks", [f"R{x:02X}-M{m}" for x in range(int(racks[1], 16), int(racks[2], 16) + 1) for m in (0, 1)]
    elif name == "UNKNOWN":
        how, mids = "left out, repeats another job", []
    else:
        how, mids = "none", []
    out = e[~e.midplane.isin(mids)]
    old = between(name, place_before) if re.match(r"^MIR-[0-9A-F]{5}-[0-9A-F]{5}-(\d+-)?\d+$", name) else []
    rows.append(dict(partition=name, midplanes_expected=n, midplanes=len(mids), how=how, jobs=int(r.jobs), node_hours=round(r.node_hours), first_and_last=len(by_name),
                     events=int(e.events.sum()), midplanes_with_events=int(e.midplane.nunique()), events_outside=int(out.events.sum()), list=" ".join(sorted(mids)), before=" ".join(sorted(old))))
R = pd.DataFrame(rows)
R.to_csv(sys.argv[1], index=False)
g = R.groupby("how").agg(partitions=("jobs", "size"), jobs=("jobs", "sum"), node_hours=("node_hours", "sum"), events=("events", "sum"), outside=("events_outside", "sum"))
print(g.to_string())
print("partitions whose size is not met", int((R.midplanes != R.midplanes_expected).sum()), "| jobs", int(R.jobs.sum()), "| share of the node-hours on partitions not read from the name alone",
      round(R.node_hours[R.how != "name"].sum() / R.node_hours.sum(), 4))
print(R[(R.events_outside > 0) | (R.midplanes != R.midplanes_expected)].drop(columns=["list", "before"]).to_string())
