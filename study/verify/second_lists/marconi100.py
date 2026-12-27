"""Lost jobs of Marconi100 from the raw monthly archives on Zenodo (10.5281/zenodo.7588815 and the records after it).

usage: marconi100.py extract WORK [PART OF]   downloads three members of every monthly archive by range requests (1.8 GB in all)
       marconi100.py list WORK                makes the two lists of lost jobs

marconi100_members.csv gives the place of the members in the archives. The members are the job table of Slurm (there is none for
March 2021), the scheduler check of every node that the monitoring runs every 15 minutes (batchs::client::state), and the boot
time that every node reports about once a minute, which serves as a heartbeat.
marconi100_labelled_nodes.txt: the 846 nodes with a public label."""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import common

STEP, WORK = sys.argv[1], sys.argv[2]
HERE = Path(__file__).resolve().parent
MEMBERS = pd.read_csv(HERE / "marconi100_members.csv", dtype={"month": str, "zenodo_record": str})
SILENCE = 300                                                                    # seconds without a heartbeat


def fetch(m):
    target = f"{WORK}/{m.month}_{m.kind}.raw"
    address = f"https://zenodo.org/api/records/{m.zenodo_record}/files/{m.month}.tar/content"
    for wait in (10, 30, 60, 120, 0):
        r = subprocess.run(["curl", "-sSL", "--max-time", "900", "-w", "%{http_code}", "-r", f"{m.offset}-{m.offset + m.bytes - 1}", "-o", target, address],
                           capture_output=True, text=True)
        if r.stdout == "206" and os.path.getsize(target) == m.bytes:
            return target
        time.sleep(wait)
    raise SystemExit(f"cannot download {m.member}: {r.stdout} {r.stderr}")


def heartbeats(path):
    """silences of more than five minutes, and the first and last heartbeat of every node in the month"""
    unit = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
    t, node, boot = [], [], []
    for b in pq.ParquetFile(path).iter_batches(1 << 21, columns=["timestamp", "value", "node"]):          # in parts: a month has 40 million rows
        c = b.column(b.schema.get_field_index("timestamp"))
        t.append(c.cast(pa.int64()).to_numpy(zero_copy_only=False) // unit[c.type.unit])
        node.append(b.column(b.schema.get_field_index("node")).cast(pa.int32()).to_numpy(zero_copy_only=False).astype("i2"))
        boot.append(b.column(b.schema.get_field_index("value")).to_numpy(zero_copy_only=False))
    t, node, boot = np.concatenate(t), np.concatenate(node), np.concatenate(boot)
    if (np.diff(node.astype("i8") * 10**10 + t) < 0).any():
        o = np.argsort(node.astype("i8") * 10**10 + t, kind="stable")
        t, node, boot = t[o], node[o], boot[o]
    same = node[1:] == node[:-1]
    k, edge = np.flatnonzero(same & (np.diff(t) > SILENCE)), np.flatnonzero(~same)
    gaps = pd.DataFrame(dict(node=node[k], before=t[k], after=t[k + 1], boot_before=boot[k], boot_after=boot[k + 1]))
    first, last = np.r_[0, edge + 1], np.r_[edge, len(t) - 1]
    return gaps, pd.DataFrame(dict(node=node[first], first=t[first], boot_first=boot[first], last=t[last], boot_last=boot[last]))


def extract(part, of):
    for month in sorted(MEMBERS.month.unique())[part::of]:
        done = f"{WORK}/m100_edges_{month}.parquet"
        if os.path.exists(done):
            continue
        for m in MEMBERS[MEMBERS.month == month].itertuples():
            raw = fetch(m)
            if m.kind == "jobs":
                pd.read_parquet(raw, columns=["job_id", "job_state", "start_time", "end_time", "nodes"]).to_parquet(f"{WORK}/m100_jobs_{month}.parquet")
            elif m.kind == "checks":
                c = pd.read_parquet(raw, filters=[("description", "==", "batchs::client::state")], columns=["timestamp", "value", "node"])
                c.assign(t=c.timestamp.astype("datetime64[s, UTC]").astype("int64"), node=c.node.astype(int))[["node", "t", "value"]].to_parquet(f"{WORK}/m100_checks_{month}.parquet")
            else:
                gaps, edges = heartbeats(raw)
                gaps.to_parquet(f"{WORK}/m100_silences_{month}.parquet")
            os.remove(raw)
        edges.to_parquet(done)
        print(month, "nodes with heartbeats", len(edges), "silences", len(gaps), flush=True)


def silences():
    """silences inside the months and across the ends of months; a last heartbeat without another one is a silence without an end"""
    months = sorted(MEMBERS.month.unique())
    s = pd.concat([pd.read_parquet(f"{WORK}/m100_silences_{m}.parquet") for m in months])
    e = pd.concat([pd.read_parquet(f"{WORK}/m100_edges_{m}.parquet") for m in months]).sort_values(["node", "first"])
    nxt = e.groupby("node")[["first", "boot_first"]].shift(-1)
    across = pd.DataFrame(dict(node=e.node, before=e["last"], after=nxt["first"], boot_before=e.boot_last, boot_after=nxt.boot_first))
    across = across[~(across.after - across.before <= SILENCE)]
    return pd.concat([s, across]).sort_values(["node", "before"]).reset_index(drop=True)


def make_lists():
    months = sorted(MEMBERS.month.unique())
    s = silences()
    s["new_boot"] = s.boot_after > s.before - 120                                # booted after the silence began
    numbers = lambda text: [int(k) for k in re.findall(r"\d+", str(text))]
    seconds = lambda c: c.astype("datetime64[s, UTC]").astype("int64")
    stamp = lambda v: pd.to_datetime(v, unit="s")

    def table(month):
        path = f"{WORK}/m100_jobs_{month}.parquet"
        if not os.path.exists(path):
            return None
        j = pd.read_parquet(path).dropna(subset=["start_time", "end_time"])       # some records have no start
        return pd.DataFrame(dict(job_id=j.job_id, state=j.job_state, start=seconds(j.start_time), end=seconds(j.end_time), nodes=j.nodes))

    # the checks as a table of nodes and quarters of an hour: 0 good, 1 bad, -1 no record
    first = min(pd.read_parquet(f"{WORK}/m100_checks_{m}.parquet", columns=["t"]).t.min() for m in months) // 900
    check = np.full((1000, 90000), -1, "i1")
    for m in months:
        c = pd.read_parquet(f"{WORK}/m100_checks_{m}.parquet")
        c = c[(c.node < 1000) & (c.t % 900 == 0)]
        check[c.node, c.t // 900 - first] = c.value > 0

    def worked_on(node, begin, until):
        """Did a job run to completion on the node in this time? A node that finishes a job is alive, and its silence is a gap in the collection."""
        o = np.argsort(begin)
        first_, last_ = np.asarray(begin)[o], np.maximum.accumulate(np.asarray(until)[o])        # last_: how far the windows opened so far reach
        found = []
        for m in months:
            if os.path.exists(f"{WORK}/m100_jobs_{m}.parquet"):
                j = pd.read_parquet(f"{WORK}/m100_jobs_{m}.parquet", columns=["job_state", "end_time", "nodes"]).dropna()
                j = j[j.job_state == "COMPLETED"]
                e = seconds(j.end_time).values
                k = np.searchsorted(first_, e, "right") - 1
                j = j.assign(end=e)[(k >= 0) & (e <= last_[np.maximum(k, 0)])]
                found.append(j[["end"]].assign(node=j.nodes.map(numbers)).explode("node").dropna())
        ends = {n: np.sort(g.end.values) for n, g in pd.concat(found).groupby("node")}
        none = np.empty(0)
        k = [np.searchsorted(ends.get(n, none), b, "right") for n, b in zip(node, begin)]
        return np.array([i < len(ends.get(n, none)) and ends[n][i] <= u for i, n, u in zip(k, node, until)], bool)

    labelled = np.loadtxt(HERE / "marconi100_labelled_nodes.txt", dtype=int)
    w = s[s.new_boot & s.after.notna() & s.node.isin(labelled)]
    times = np.sort(w.before.unique())
    failed_jobs, near = [], []
    for m in months:
        j = table(m)
        if j is None:
            continue
        failed_jobs.append(j[j.state == "NODE_FAIL"])
        k = np.searchsorted(times, j.start.values)                               # jobs that ran at the time of some loss
        near.append(j[(k < len(times)) & (times[np.minimum(k, len(times) - 1)] < j.end.values + 120)])
    key = ["job_id", "start", "end"]

    # list 1: jobs that the scheduler ended as NODE_FAIL
    def failed(node, end):
        k = end // 900 - first
        for i in range(k, k + 4):
            if check[node, i] == 1:
                before = check[node, i - 5:i]
                return bool((before >= 0).any() and before[before >= 0][-1] == 0)
        return False

    f = pd.concat(failed_jobs).drop_duplicates(key).sort_values("end", kind="stable").reset_index(drop=True)
    f["incident"] = common.incidents(stamp(f.end))
    by_node = dict(tuple(s.groupby("node")))
    rows, silent = [], []
    for x in f.itertuples():
        bad = [n for n in numbers(x.nodes) if n < 1000 and failed(n, x.end)]
        rows.append((len(numbers(x.nodes)), len(bad)))
        for n in bad:
            g = by_node.get(n)
            if g is not None:
                g = g[(g.before <= x.end) & ~(g.after < x.end - 120) & ~(g.after.isna() & (x.end - g.before <= SILENCE))]
                g = g[(g.before >= x.end - 7200) | (g.after <= x.end + 7200)]     # silent for hours before and after the end: this does not date it
                silent += [(x.Index, n, b, bool(new), x.end) for b, new in zip(g.before, g.new_boot)]
    f[["nodes", "failed_nodes"]] = rows
    q = pd.DataFrame(silent, columns=["row", "node", "loss", "new_boot", "end"])
    q["worked_on"] = worked_on(q.node, q.loss + SILENCE, q.end)
    dated = q[~q.worked_on].sort_values(["loss", "node"]).drop_duplicates("row").set_index("row")
    f = f.join(dated[["loss", "node", "new_boot"]])
    f["loss"], f["start"], f["end"] = stamp(f.loss.astype(float)), stamp(f.start), stamp(f.end)
    dated = f[f.loss.notna()]
    common.save(WORK, "marconi100", f[["job_id", "start", "loss", "end", "nodes", "incident", "node", "new_boot"]],
                {"months with a job table": len(failed_jobs), "jobs that ended as NODE_FAIL": len(f), "without a list of nodes": int((f.nodes == 0).sum()),
                 "incidents": f.incident.nunique(), "with a failed node": int((f.failed_nodes > 0).sum()), "with a dated loss": len(dated), "their incidents": dated.incident.nunique(),
                 "node came back with a new boot time": int((dated.new_boot == True).sum()), "silent nodes that finished a job after the last heartbeat": int(q.worked_on.sum())})

    # list 2: every job on a labelled node that fell silent and came back with a new boot time
    r = pd.concat(near).drop_duplicates(key)
    r = r.assign(node=r.nodes.map(numbers)).explode("node").dropna(subset="node").astype({"node": int})
    h = r.merge(w[["node", "before"]].rename(columns={"before": "loss"}), on="node")
    h = h[(h.start <= h.loss) & (h.end > h.loss - 120)].sort_values(["loss", "node", "start"]).reset_index(drop=True)
    h = h.merge(h[h.end > h.loss][["node", "loss"]].drop_duplicates(), on=["node", "loss"])       # a job was on the node at its last heartbeat
    u = h[["node", "loss"]].drop_duplicates().merge(w.rename(columns={"before": "loss"})[["node", "loss", "after"]], on=["node", "loss"])
    u["worked_on"] = worked_on(u.node, u.loss + SILENCE, u.after)
    h = h.merge(u[~u.worked_on][["node", "loss"]], on=["node", "loss"])
    silent = h[["node", "loss"]].drop_duplicates()
    for k in ("start", "loss", "end"):
        h[k] = stamp(h[k])
    h["incident"] = common.incidents(h.loss)
    common.save(WORK, "marconi100_lost_node", h[["job_id", "start", "loss", "end", "node", "state", "incident"]],
                {"silences of more than five minutes": len(s), "with a new boot time": int((s.new_boot & s.after.notna()).sum()), "on a labelled node with a job": len(u), "of these the node finished a job in the silence": int(u.worked_on.sum()),
                 "jobs on lost nodes": len(h), "jobs": len(h.drop_duplicates(["job_id", "start"])), "incidents": h.incident.nunique()})


if STEP == "extract":
    extract(*map(int, sys.argv[3:5])) if len(sys.argv) > 3 else extract(0, 1)
else:
    make_lists()
