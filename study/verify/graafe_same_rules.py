"""Does the program that judges GRAAFE (code/aq2_graafe_eval.py) apply the rules by which our own predictors were judged?

The unchanged program receives the stored scores of our three predictors (seed 0) in place of those of GRAAFE. It must give
back what other programs had computed for them: the AUROC before the loss (results/m100_full/b11_0.parquet), the score by time
to the loss (b13_seed0.parquet) and every warning at every budget (data/tables/marconi100_alerts_seed0.parquet).  The format
has one column of scores for two uses in blocks 154 and 157, so the warnings of folds 155 and 158 cannot be compared.
Needs the scores of all nodes in /tmp/work; not part of reproduce.sh.
usage: python3 graafe_same_rules.py INFO.jsonl WORK_DIR OUT.csv      (INFO.jsonl: written by aq1_graafe.py; only its format is used)
"""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path[:0] = ["/tmp/work/code"]
import numpy as np
import pandas as pd
from common import T, block, nodes

info, work, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ROOT = Path(__file__).resolve().parents[1]
COLUMN = {153: 2, 154: 3, 155: 3, 156: 4, 157: 5, 158: 5}                              # as in aq2: test block -> column of the network
BINS = [-1440, -720, -360, -180, -90, -60, -45, -30, -15, 0, 10, 20, 30]
z = np.load("/tmp/work/b4_seed0.npz")
key = z["key"]
unit, slot = key // T, key % T
b = block[slot]
published = pd.read_parquet(ROOT / "results/m100_full/b11_0.parquet").query("variant == 'V0'").set_index("set").auc
curve = pd.read_parquet("/tmp/work/b13_seed0.parquet")
curve["bin"] = pd.cut(curve.d, BINS)
alerts = pd.read_parquet(ROOT / "data/tables/marconi100_alerts_seed0.parquet")
rows = []
for i, name in enumerate("ABC"):
    scores = z["P"]
    P = np.full((len(key), 6), np.nan, "f4")
    for f, c in COLUMN.items():
        P[b == f, c] = scores[b == f, i]
    for f in (153, 154, 156, 157):                                                     # validation scores of the model of fold f in the block before
        P[b == f - 1, COLUMN[f]] = scores[b == f - 1, 3 + i]
    P[b >= 157, 1] = scores[b >= 157, i]                                               # the column of the released network must not be empty
    del scores
    folder = work / name
    (folder / "in").mkdir(parents=True, exist_ok=True)
    (folder / "out").mkdir(exist_ok=True)
    np.savez(folder / "in" / "0.npz", n=nodes[unit], t=slot, P=P)
    del P
    shutil.copy(info, folder / "in" / "info.jsonl")
    subprocess.run([sys.executable, str(ROOT / "code/aq2_graafe_eval.py"), str(folder / "in"), str(folder / "out")], check=True, stdout=subprocess.DEVNULL)
    auc = pd.read_csv(folder / "out/auc.csv", index_col=0).auc["G6"]
    rows.append(dict(predictor=name, quantity="AUROC 15 to 90 minutes before the loss", here=auc, before=published[name], equal=abs(auc - published[name]) < 1e-9))
    new = pd.read_csv(folder / "out/curve.csv").G.values
    old = curve.groupby("bin", observed=True).apply(lambda g: g.groupby("inc")[name].mean().mean()).values
    rows.append(dict(predictor=name, quantity="score by time to the loss, largest difference of 12 values", here=np.abs(new - old).max(), before=0., equal=np.abs(new - old).max() < 1e-4))
    a = pd.read_parquet(folder / "out/marconi100_alerts_graafe.parquet")
    keys = ["fold", "budget", "part", "unit", "t"]
    mine, theirs = (d[(d.set == s) & d.fold.isin([153, 154, 156, 157])][keys].sort_values(keys).values for d, s in ((a, "G"), (alerts, name)))
    rows.append(dict(predictor=name, quantity="warnings of four folds at six budgets", here=len(mine), before=len(theirs), equal=mine.shape == theirs.shape and bool((mine == theirs).all())))
    shutil.rmtree(folder)
R = pd.DataFrame(rows)
R.to_csv(out, index=False)
print(R.to_string(index=False))
