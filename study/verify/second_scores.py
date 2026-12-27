"""Do the stored scores of the learned models equal those that scikit-learn computes from the inputs? (The first programs score with a faster function of their own.)

The inputs are the rows of code/an1_input_rows.py, which verify/second_inputs.py and second_inputs_stampede.py have computed a second time.
usage: second_scores.py mira|theta|stampede ROWS.parquet FOLDER OUT.csv [T0 T1 CUT]
FOLDER: the working folder of the training program, with the models and the scores; T0, T1, CUT: begin and end of the period and of the later part, in seconds"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEM, ROWS, FOLDER, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
t0, t1, cut = map(float, sys.argv[5:8])
rows, names = pd.read_parquet(ROWS), json.loads(ROWS.with_suffix(".json").read_text())
X = rows.drop(columns=[c for c in ("hour", "unit", "t", "host", "jid", "before_loss") if c in rows]).to_numpy("f4")
now = rows.t.to_numpy(float) if SYSTEM == "stampede" else names["base"] + rows.hour.to_numpy() * 3600.0
job_first = SYSTEM != "stampede"                                               # order of the inputs in the two training programs
groups = {"job": range(5), "hw": range(5, X.shape[1])} if job_first else {"usage": range(12), "job": range(12, X.shape[1])}
groups["both"] = range(X.shape[1])
models = {}
for f in [FOLDER / f"{SYSTEM}_models.pkl"] if job_first else sorted(FOLDER.glob("models_*.pkl")):
    models.update(pickle.loads(f.read_bytes()))
if not job_first:
    month = pd.to_datetime(rows.t.iloc[0], unit="s").strftime("%Y-%m")
    z = np.load(FOLDER / f"score_{month}.npz")
    at = pd.MultiIndex.from_arrays([z["t"], z["host"], z["jid"]]).get_indexer(pd.MultiIndex.from_arrays([rows.t, rows.host, rows.jid]))
    assert (at >= 0).all()

out = []
for (group, seed, part), model in models.items():
    # models trained on the first 30% and 45% score the middle of the period, the last ones the rest
    low, high = {"a": (t0 + 0.30 * (t1 - t0), t0 + 0.45 * (t1 - t0)), "b": (t0 + 0.45 * (t1 - t0), cut), "f": (cut, np.inf)}[part]
    s = (now >= low) & (now < high)
    if not s.any():
        continue
    if job_first:
        stored = np.load(FOLDER / f"{SYSTEM}_full_{group}_{seed}.npy", mmap_mode="r")
        first_hour = int(np.ceil((t0 + 0.30 * (t1 - t0) - names["base"]) / 3600))
        a = np.array([stored[h - first_hour, u] for h, u in zip(rows.hour[s], rows.unit[s])], float)
    else:
        a = z[f"{group}|{seed}"][at[s]].astype(float)
    b = model.decision_function(X[s][:, list(groups[group])])
    out.append(dict(system=SYSTEM, inputs=group, seed=seed, part=part, rows=int(s.sum()), different=int((~(np.abs(a - b) <= 2e-3 * np.maximum(np.abs(b), 1))).sum()), largest_difference=np.nanmax(np.abs(a - b))))
T = pd.DataFrame(out)
old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
pd.concat([old[old.system != SYSTEM] if len(old) else old, T], ignore_index=True).to_csv(OUT, index=False)
print(SYSTEM, len(T), "models and parts,", int(T.rows.sum()), "scores,", int(T.different.sum()), "different, largest difference", round(T.largest_difference.max(), 5))
