"""A second program for GRAAFE before and after the loss of a node (Section 4.2; supplement, "GRAAFE").

Written from the text of the paper, without the first program (code/aq2_graafe_eval.py), the library or the stored random
windows. It starts from the scores of code/aq1_graafe.py (one file per rack), the list of lost jobs in results/ledger, the list
of all failing nodes of these jobs (a job can lose several nodes at once) and the mask of the slots that count, which the package
of our earlier audit holds (results/cache_main.npz, "scorable"). The random windows are drawn anew, so small differences are expected; every value is compared with results/graafe.

usage: second_graafe.py SCORES_DIR PACKAGE FAILING_NODES.parquet CACHE.npz OUT.csv"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCORES, ROOT, FAILING, CACHE, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
QUARTER, WINDOWS, rng = 900.0, 200_000, np.random.default_rng(20261227)
utc = lambda s: (pd.to_datetime(s) - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()

# the test blocks: a slot is named by the time at which it closes
slots = pd.read_parquet(ROOT / "data/tables/marconi100_slots.parquet")
block_of = dict(zip(np.round(slots.t / QUARTER).astype(int), slots.block))
lost = pd.read_csv(ROOT / "results/ledger/marconi100_node_fail_jobs.csv")
lost["S"], lost["a"], lost["E"] = utc(lost.loss_used_utc), utc(lost.start_utc), utc(lost.recorded_end_utc)
lost = lost[lost.in_test_period.astype(bool)][["record", "job_id", "S", "a", "E", "incident"]]
# every failing node of these jobs, with the minutes from the recorded end to its own last heartbeat and to its label
fail = pd.read_parquet(FAILING)[["i", "node", "sil", "lab"]].merge(lost, left_on="i", right_on="record")
fail["own"], fail["label"] = fail.E + 60 * fail.sil, fail.E + 60 * fail.lab

# column of the network that was trained on the data before the block; the released network was made for blocks 157 and 158
before = {153: 2, 154: 3, 155: 3, 156: 4, 157: 5, 158: 5}
tables = {}
for f in glob.glob(f"{SCORES}/*.npz"):
    if not re.fullmatch(r"\d+\.npz", Path(f).name):
        continue
    z = np.load(f)
    close = z["t"].astype(int) + 1761888 + 1                                           # number of the quarter of an hour at whose end the score exists
    b = np.array([block_of.get(c, 0) for c in close])
    keep = b >= 153
    n, close, b, P = z["n"][keep].astype(int), close[keep], b[keep], z["P"][keep].astype(float)
    again = np.full(len(b), np.nan)
    for k, column in before.items():
        again[b == k] = P[b == k, column]
    tables[int(Path(f).stem)] = pd.DataFrame(dict(node=n, q=close, block=b, again=again, first=np.where(b >= 157, P[:, 0], np.nan), second=np.where(b >= 157, P[:, 1], np.nan)))
D = pd.concat(tables.values(), ignore_index=True).sort_values(["node", "q"], ignore_index=True)
stored = pd.read_csv(ROOT / "results/graafe/racks.csv")
z = np.load(CACHE)
line = pd.Series(range(len(z["nodes"])), index=z["nodes"].astype(int)).reindex(D.node).to_numpy()
slot = D.q.to_numpy() - int(z["t0"]) - 1
counts = np.unpackbits(z["scorable"], axis=1).astype(bool)
D = D[~np.isnan(line)].assign(ok=counts[line[~np.isnan(line)].astype(int), slot[~np.isnan(line)]])
D = D[D.ok].reset_index(drop=True)                                                       # only slots that count
D["released"] = D.second if stored.g24_seen_theirs.median() > stored.g24_sorted_theirs.median() else D["first"]
by_node = {n: g for n, g in D.groupby("node")}
print(len(tables), "racks,", len(D), "scores,", len(by_node), "nodes")

# random windows: five quarters of an hour in a row on one node, all with a score
row_ok = (D.node.shift(-4) == D.node) & (D.q.shift(-4) == D.q + 4)


def windows(name, block):
    begin = np.flatnonzero(row_ok & (D.block == block) & D[name].notna())
    begin = rng.choice(begin, min(WINDOWS, len(begin)), replace=False)
    return np.stack([D[name].to_numpy()[begin + k] for k in range(5)], 1), D.node.to_numpy()[begin] // 20


def below(x, others):
    others = others[np.isfinite(others)]
    return ((others < x).sum() + 0.5 * (others == x).sum()) / len(others)


def before_the_loss(name, blocks, same_rack=False):
    drawn, rows = {}, []
    for r in fail.itertuples():
        if r.node not in by_node:
            continue
        g = by_node[r.node]
        minutes = (r.S - g.q * QUARTER) / 60
        g = g[(minutes >= 15) & (minutes <= 90) & (g.q * QUARTER > r.a) & g.block.isin(blocks)]
        v = g[name].to_numpy()
        if not np.isfinite(v).any():
            continue
        k = g.block.iloc[0]
        if k not in drawn:
            drawn[k] = windows(name, k)
        w, rack = drawn[k]
        w = w[rack == r.node // 20] if same_rack else w
        rows.append((r.incident, below(np.nanmax(v), np.nanmax(w[:, :min(len(v), 5)], 1))))
    v = pd.DataFrame(rows, columns=["incident", "auc"]).groupby("incident").auc.mean()
    return v.mean(), len(v), len(rows)


def around_the_loss(name, blocks, low, high):
    """mean percentile of the failing nodes' scores between low and high minutes after their own loss and before the label, over incidents"""
    rows, scale, done = [], {b: np.sort(D[name][D.block == b].dropna().to_numpy()) for b in blocks}, set()
    for r in fail[fail.own.notna()].itertuples():
        g = by_node.get(r.node)
        if g is None:
            continue
        minutes = (g.q * QUARTER - r.own) / 60
        g = g[(minutes >= low) & (minutes <= high) & (g.q <= r.label // QUARTER + 1) & g.block.isin(blocks) & g[name].notna()]
        for q, k, x in zip(g.q, g.block, g[name]):
            if (r.node, q) not in done:                                                  # two jobs on one node count once
                done.add((r.node, q))
                rows.append((r.incident, (np.searchsorted(scale[k], x) + np.searchsorted(scale[k], x, "right")) / 2 / len(scale[k])))
    v = pd.DataFrame(rows, columns=["incident", "share"]).groupby("incident").share.mean()
    return v.mean(), len(v), len(rows)


late, every = [157, 158], list(range(153, 159))
A, after = pd.read_csv(ROOT / "results/graafe/auc.csv", index_col="network"), pd.read_csv(ROOT / "results/graafe/after.csv", index_col="network")
out = []
for what, first, second in [
    ("AUROC 15 to 90 min before the loss, trained again", (A.auc["G6"], A.incidents["G6"]), before_the_loss("again", every)),
    ("AUROC 15 to 90 min before the loss, released", (A.auc["G24"], A.incidents["G24"]), before_the_loss("released", late)),
    ("the same against windows of the same rack, trained again", (A.auc["G6, same rack"], A.incidents["G6, same rack"]), before_the_loss("again", every, True)),
    ("the same against windows of the same rack, released", (A.auc["G24, same rack"], A.incidents["G24, same rack"]), before_the_loss("released", late, True)),
    ("percentile 10 to 30 min after the loss, trained again", (after.after["G"], after.after_incidents["G"]), around_the_loss("again", every, 10, 30)),
    ("percentile 10 to 30 min after the loss, released", (after.after["G24"], after.after_incidents["G24"]), around_the_loss("released", late, 10, 30)),
]:
    out.append(dict(quantity=what, first_program=first[0], first_incidents=int(first[1]), second_program=second[0], second_incidents=second[1], nodes=second[2], difference=second[0] - first[0]))
out = pd.DataFrame(out)
out.to_csv(OUT, index=False)
print(out.round(4).to_string())
