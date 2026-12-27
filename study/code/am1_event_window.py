"""Event standard on Marconi100 with another window: does it matter that a warning must come 30 to 90 minutes before the change of
the label (the window for which the published models were trained) and not 15 to 90 minutes, as before a loss on the other systems?

usage: am1_event_window.py TABLES CHOICES OUT.csv       CHOICES: folder with the choices of the paper (results/final4)"""
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

TABLES, CHOICES, OUT = sys.argv[1:4]
EXAMPLE = Path(__file__).resolve().parents[1] / "toolkit" / "examples" / "m100.py"
rows = []
with tempfile.TemporaryDirectory() as work:
    runs = [subprocess.Popen([sys.executable, "-I", str(EXAMPLE), TABLES, work, f"seed{k}", "0",
                              '{"scheme":"partner","name":"label15","label_late":15}'], stdout=subprocess.DEVNULL) for k in range(3)]
    assert all(r.wait() == 0 for r in runs)
    for k in range(3):
        key = ["fold", "budget", "standard"]
        paper = pd.read_csv(f"{CHOICES}/m100_choice_seed{k}_partner.csv").set_index(key)
        other = pd.read_csv(f"{work}/m100_choice_seed{k}_label15.csv").set_index(key).loc[paper.index]
        rest = paper.index.get_level_values("standard") != "events"
        assert (paper.pick[rest] == other.pick[rest]).all()                    # the other standards do not use this window
        a, b = paper[~rest], other[~rest]
        for window, d in (("30 to 90", a), ("15 to 90", b)):
            rows.append(dict(seed=k, window=window, choices=len(d), deployed=int((d.pick != "none").sum()), other_choice=int((a.pick != b.pick).sum()),
                             later=int(d.later.sum()), expected=d.expected.sum(), saved=d.saved.sum(), spent=d.spent.sum()))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
print(R.round(1).to_string(index=False))
print(R.groupby("window")[["choices", "deployed", "other_choice", "later", "expected", "saved", "spent"]].sum().round(1).to_string())
