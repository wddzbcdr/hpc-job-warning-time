"""Rows and inputs of the learned models for verify/second_inputs.py and verify/second_inputs_stampede.py: a sample of random rows with a job
and all rows 15 to 90 minutes before a loss, with the values that the training programs (l1c_learn.py, m1_learn.py) compute. Those programs are run
unchanged up to the point where they have defined their inputs.

usage: an1_input_rows.py mira|theta OUT.parquet          rows after the first 30% of the period
       an1_input_rows.py stampede OUT.parquet 2017-06    rows of one month
Also writes OUT.json with the names that the numbers stand for (messages, units, queues)."""
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parent
SYSTEM, TARGET, MONTH = sys.argv[1], sys.argv[2], (sys.argv + [None])[3]
RANDOM_ROWS, choose = 2000, np.random.default_rng(5)


def store(table, names):
    table.to_parquet(TARGET)
    json.dump(names, open(TARGET.replace(".parquet", ".json"), "w"))
    print(SYSTEM, len(table), "rows,", int(table.before_loss.sum()), "of them before a loss")


if SYSTEM == "stampede":
    source = (CODE / "m1_learn.py").read_text()
    sys.argv = ["m1_learn.py", "rows", "0", "1"]
    exec(source[:source.index("if MODE=='rows':")])
    r, t, X = rows(P + f"feat/{MONTH}.parquet")
    y, ban = label(r.host.values.astype("f8"), r.jid.values, t)
    s = np.r_[np.flatnonzero(y >= 0), choose.choice(len(r), RANDOM_ROWS, replace=False)]
    D = pd.DataFrame(X[s], columns=COL)
    for i, (name, values) in enumerate(dict(t=r.t.values[s], host=r.host.values[s], jid=r.jid.values[s], before_loss=(np.arange(len(s)) < (y >= 0).sum()).astype(int)).items()):
        D.insert(i, name, values)
    store(D, dict(queues=list(Q)))
else:
    source = (CODE / "l1c_learn.py").read_text()
    sys.argv = ["l1c_learn.py", SYSTEM, "1"]
    exec(source[:source.index("set_num_threads(int(sys.argv[2])); STEP=360")])
    chosen = [np.array([k for k in pos if c30 <= k[0] < t1])]
    while sum(map(len, chosen[1:])) < RANDOM_ROWS:
        h, unit = choose.integers(int(np.ceil(c30)), int(t1), 4 * RANDOM_ROWS), choose.integers(0, NU, 4 * RANDOM_ROWS)
        busy_ = jat[h, holder[unit]] >= 0
        chosen.append(np.c_[h[busy_], unit[busy_]])
    before = len(chosen[0])
    chosen = np.concatenate(chosen)[:before + RANDOM_ROWS]
    out = []
    for hour in np.unique(chosen[:, 0]):
        _, units_, X = chunk(int(hour), int(hour) + 1)
        i = np.flatnonzero(chosen[:, 0] == hour)
        at = pd.Series(np.arange(len(units_)), index=units_).reindex(chosen[i, 1]).to_numpy()
        i, at = i[np.isfinite(at)], at[np.isfinite(at)].astype(int)            # a unit whose job ended before the full hour has no row
        d = pd.DataFrame(X[at], columns=COL)
        for n, (name, values) in enumerate(dict(hour=int(hour), unit=chosen[i, 1], before_loss=(i < before).astype(int)).items()):
            d.insert(n, name, values)
        out.append(d)
    units_ = [str(x) for x in np.load("/tmp/alcf/red/warn.npz")["boards"]] if SYSTEM == "mira" else list(range(NU))
    store(pd.concat(out, ignore_index=True), dict(messages=[str(z["names"][i]) for i in top], base=base, c30=float(c30), units=units_))
