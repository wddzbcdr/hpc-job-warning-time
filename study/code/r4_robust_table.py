"""Summary of the runs of r3_robust.py: how often each standard deploys something under every setting, and what the deployments do later.

usage: r4_robust_table.py ROBUST_DIR SHIFT_DIR     (writes summary.csv into both folders, and shift/passes.csv: how many rules pass each test
                                                   in the selection period, from the files *_rules.csv, which only a new run leaves behind)"""
import re
import sys
from pathlib import Path

import pandas as pd

robust, shift = Path(sys.argv[1]), Path(sys.argv[2])


def summary(path, **key):
    d = pd.read_csv(path)
    return [dict(**key, standard=s, choices=len(g), deployed=int((g.pick != "none").sum()), later=g.later.sum(), later_max=g.later.max(), expected=g.expected.sum(),
                 expected_at_max=g.expected[g.later.idxmax()], saved=g.saved.sum(), spent=g.spent.sum(), saved_max=g.saved.max(), spent_at_max=g.spent[g.saved.idxmax()],
                 picks=" | ".join(sorted(set(map(str, g.pick[g.pick != "none"]))))[:120]) for s, g in d.groupby("standard", sort=False)]


rows = []
for f in sorted(robust.glob("*choice*.csv")):
    m = re.fullmatch(r"m100_choice_seed0_(.+)", f.stem) or re.fullmatch(r"(?:mira|theta|stampede|intrepid)_(.+)_choice", f.stem)
    rows += summary(f, setting=m[1], system=f.stem.split("_")[0])
O = pd.DataFrame(rows)
O.to_csv(robust / "summary.csv", index=False)
O["cell"] = O.deployed.astype(str) + "/" + O.choices.astype(str)
print(O.pivot_table(index="setting", columns=["system", "standard"], values="cell", aggfunc="first").to_string())
print("both tests deploy something:", O[(O.standard == "tests 1 and 2") & (O.deployed > 0)][["setting", "system", "deployed", "later", "saved", "spent", "picks"]].round(1).to_string(index=False), sep="\n")
rows = []
for f in sorted(shift.glob("*_choice.csv")):
    m = re.fullmatch(r"(mira|theta)_(?:(G15_|G30_|B))?S?(\d+)_choice", f.stem)
    guard = {None: 0, "G15_": 15, "G30_": 30, "B": int(m[3])}[m[2]]
    rows += summary(f, system=m[1], shift=int(m[3]), guard=guard, lead=15 + (int(m[3]) if m[2] == "B" else 0))
S = pd.DataFrame(rows).sort_values(["system", "lead", "guard", "shift"])
S.to_csv(shift / "summary.csv", index=False)
b = S[S.standard == "tests 1 and 2"]
print(b.pivot_table(index="shift", columns=["system", "lead", "guard"], values="deployed", aggfunc="first").to_string())
rows = []
for f in sorted(shift.glob("*_rules.csv")):
    m = re.fullmatch(r"(mira|theta)_(?:(G15_|G30_|B))?S?(\d+)_rules", f.stem)
    d = pd.read_csv(f)
    first, second = (d[k].astype(str).str.lower().eq("true") for k in ("gate1", "gate2"))
    rows.append(dict(system=m[1], shift=int(m[3]), guard={None: 0, "G15_": 15, "G30_": 30, "B": int(m[3])}[m[2]], lead=15 + (int(m[3]) if m[2] == "B" else 0),
                     rules=len(d), test_1=int(first.sum()), test_2=int(second.sum()), both=int((first & second).sum())))
if rows:
    P = pd.DataFrame(rows).sort_values(["system", "lead", "guard", "shift"])
    P.to_csv(shift / "passes.csv", index=False)
    print(P[(P.guard == 0) & (P.lead == 15)].to_string(index=False))
