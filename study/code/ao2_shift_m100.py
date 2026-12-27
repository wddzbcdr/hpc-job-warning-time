"""Addendum AE, step 3: how often do the standards deploy the real warnings of Marconi100 when their times are random?

All warnings of the three candidates move together by one random number of 15-minute slots with data per block, at least three days
away from no shift. The units stay the same. Test 1 is computed for every shift from the positions of the warnings in the row of
slots; the account of test 2 only where test 1 passes. Blocks, budgets, selection data, checkpoints and intervals are those of
toolkit/examples/m100.py, whose definitions are reused. For a few shifts the result is compared with the library.
usage: ao2_shift_m100.py TABLES OUT_DIR [shifts, default 1000]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import poisson

tables, out = sys.argv[1:3]
SHIFTS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
example = Path(__file__).resolve().parents[1] / "toolkit" / "examples" / "m100.py"
source = example.read_text()
source = source[:source.index("rows, cache = [], {}")]
THREE_DAYS = 3 * 96


@njit
def windows(place, unit, first, last, start, size, shift, held):
    """for every shift and lost job: number of warnings in the window before the loss, and is one of them on a unit of the job?"""
    count, hit = np.zeros(shift.shape, np.int64), np.zeros(shift.shape, np.bool_)
    for i in range(shift.shape[0]):
        for j in range(len(first)):
            if last[j] < first[j]:
                continue
            a = start[j] + (first[j] - start[j] - shift[i, j]) % size[j]                 # the window moves back instead of the warnings
            b = start[j] + (last[j] - start[j] - shift[i, j]) % size[j]
            for part in range(2):
                if a <= b:
                    if part:
                        break
                    lo, hi = a, b
                else:
                    lo, hi = (a, start[j] + size[j] - 1) if part == 0 else (start[j], b)
                k = np.searchsorted(place, lo)
                while k < len(place) and place[k] <= hi:
                    count[i, j] += 1
                    hit[i, j] |= held[j, unit[k]]
                    k += 1
    return count, hit


def test_1(count, hit, share, incident):
    """incidents warned, Poisson mean and p for every shift"""
    order = np.argsort(incident, kind="stable")
    cut = np.flatnonzero(np.r_[True, np.diff(incident[order]) != 0])
    miss = count * np.log1p(-np.minimum(share, 1 - 1e-12))[None, :]
    mean = (1 - np.exp(np.add.reduceat(miss[:, order], cut, axis=1))).sum(1)
    hits = (np.add.reduceat(hit[:, order].astype(int), cut, axis=1) > 0).sum(1)
    return hits, mean, np.where(hits > 0, poisson.sf(hits - 1, mean), 1.0)


shares, bills = [], []
for seed in range(3):
    sys.argv = [str(example), tables, out, f"seed{seed}"]
    scope = {"__file__": str(example), "__name__": "part"}
    exec(compile(source, str(example), "exec"), scope)
    jc, blocks, lost, history, read = (scope[k] for k in ("jc", "blocks", "lost", "history", "read"))
    CHECKPOINT, INTERVAL, UNITS, W = (scope[k] for k in ("CHECKPOINT", "INTERVAL", "UNITS", "W"))
    rows = read("job_rows")
    index, held_by = jc.JobIndex(rows), rows[rows.job.isin(lost.job.unique())].groupby("job").unit.unique()
    grid = {b: np.sort(g.t.values) for b, g in read("slots").groupby("block")}
    offset = dict(zip(grid, np.cumsum([0] + [len(x) for x in grid.values()])))
    u = (np.random.default_rng(1).uniform(3, 1e9, (SHIFTS, 7)) % 1e6) / 1e6
    move = {b: THREE_DAYS + (u[:, b - 152] * (len(grid[b]) - 2 * THREE_DAYS + 1)).astype(int) for b in grid}
    for f in scope["FOLDS"]:
        d = lost[lost.block.isin(range(152, f))].sort_values("S", kind="stable").drop_duplicates(["inc", "job"]).reset_index(drop=True)
        held = np.zeros((len(d), rows.unit.max() + 1), bool)
        for i, (j, x) in enumerate(zip(d.job, d.unit)):
            held[i, held_by.get(j, [x])] = True
        lo, hi = np.maximum(d.S - W.early * 60, d.a).values, (d.S - W.late * 60).values
        first = np.array([offset[b] + np.searchsorted(grid[b], x, "left") for b, x in zip(d.block, lo)])
        last = np.array([offset[b] + np.searchsorted(grid[b], x, "right") - 1 for b, x in zip(d.block, hi)])
        start, size = np.array([offset[b] for b in d.block]), np.array([len(grid[b]) for b in d.block])
        shift = np.stack([move[b] for b in d.block], axis=1)
        share, incident = d.units.values / UNITS, pd.factorize(d.inc.values)[0]
        for budget in scope["BUDGETS"]:
            p, moved = {}, {}
            for m in "ABC":
                g = history(f, budget, m)[["t", "unit", "block"]].reset_index(drop=True)
                at = np.array([np.searchsorted(grid[b], t) for b, t in zip(g.block, g.t)], dtype=np.int64)
                where = g.block.map(offset).values + at
                assert all(grid[b][k] == t for b, k, t in zip(g.block, at, g.t))
                order = np.argsort(where, kind="stable")

                def shifted(i, g=g, at=at):
                    """the warnings with the i-th shift; i = -1: as they are"""
                    if i < 0:
                        return g[["t", "unit"]]
                    t = [grid[b][(k + move[b][i]) % len(grid[b])] for b, k in zip(g.block, at)]
                    return pd.DataFrame(dict(t=t, unit=g.unit.values))

                args = where[order], g.unit.values[order].astype(np.int64), first, last, start, size
                h, mean, p[m] = test_1(*windows(*args, shift, held), share, incident)
                moved[m] = shifted
                if budget == 5:                                          # the library must give the same numbers
                    h0, mean0, _ = test_1(*windows(*args, np.zeros((1, len(d)), np.int64), held), share, incident)
                    for i, a, b in ((-1, h0[0], mean0[0]), (0, h[0], mean[0]), (1, h[1], mean[1])):
                        e = jc.evidence(shifted(i), d, UNITS, W, index.at(shifted(i)))
                        assert a == e["hits"] and abs(b - e["expected"]) < 1e-6, (seed, f, m, i, a, b, e)
            P = np.array([p[m] for m in "ABC"])
            passed, both = P < 0.05 / 3, set()
            for i in np.flatnonzero(passed.any(0)):
                for q in np.flatnonzero(passed[:, i]):
                    _, spent, saved = jc.bill(index.at(moved["ABC"[q]](i)), d, CHECKPOINT, INTERVAL[f], W)
                    bills.append(dict(seed=seed, fold=f, budget=budget, shift=i, model="ABC"[q], saved=saved.sum(), low=jc.gamma_lower(saved.values), spent=spent))
                    if bills[-1]["low"] > spent:
                        both.add(i)
            shares.append(dict(seed=seed, fold=f, budget=budget, each=(P < 0.05).any(0).mean(), test1=passed.any(0).mean(), both=len(both) / SHIFTS))
    print("seed", seed, "done", flush=True)
Z = pd.DataFrame(shares)
Z.to_csv(f"{out}/q2_m100_shifts.csv", index=False)
pd.DataFrame(bills).to_csv(f"{out}/q2_m100_shift_bills.csv", index=False)
print(Z.groupby("budget")[["each", "test1", "both"]].mean().round(4).to_string())
print(Z[["each", "test1", "both"]].mean().round(4).to_dict())
