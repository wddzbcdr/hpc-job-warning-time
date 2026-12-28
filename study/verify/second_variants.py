"""Runs the second implementation of the two tests under the other settings (supplement, "Robustness"; results/robust) and counts the numbers that agree.

Every run compares the interval between checkpoints, both tests of every candidate, the choices of the job standards, and what every chosen candidate does later. For the event standard the
second program takes over the choice and only recomputes its later outcome. The first version of the tests ("unit") is not covered.

usage: second_variants.py TABLES ROBUST OUT.csv PROCESSES [TASK_TABLES]     TASK_TABLES: tables of Mira with the lost task in place of the lost job"""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

TABLES, ROBUST, OUT, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
PROGRAM = Path(__file__).resolve().parent / "second_implementation.py"
SETTINGS = {
    "base": {}, "late5": {"late": 5}, "late30": {"late": 30}, "early60": {"early": 60}, "early180": {"early": 180}, "early1440": {"early": 1440},
    "gap10": {"incident_gap": 10}, "gap60": {"incident_gap": 60}, "gap180": {"incident_gap": 180}, "merge30": {"merge": 30}, "merge120": {"merge": 120},
    "phi10": {"share": .1}, "phi100": {"share": 1}, "never": {"hours": 1e9}, "half": {"factor": .5}, "double": {"factor": 2},
    "Sminus5": {"shift_S": -5}, "Splus5": {"shift_S": 5}, "Splus15": {"shift_S": 15}, "guard15": {"guard": 15},
    "err5": {"late": 20, "guard": 5}, "err15": {"late": 30, "guard": 15}, "err30": {"late": 45, "guard": 30}}
runs = [(name, system, TABLES, s) for name, s in SETTINGS.items() for system in ("m100", "stampede", "theta", "mira")]
runs += [("lostnode", "m100_lost_node", TABLES, {}), ("lostnode_nc", "m100_lost_node", TABLES, {"endpoint": "lost node, not completed"})]
runs += [("ended15", system, TABLES, {"ended_within": 15}) for system in ("theta", "mira", "intrepid")]
if len(sys.argv) > 5:
    runs.append(("task", "mira", sys.argv[5], {}))


def run(x):
    name, system, tables, setting = x
    p = subprocess.run([sys.executable, "-I", str(PROGRAM), tables, ROBUST, system, "--setting", name, json.dumps(setting)], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1"))
    m = re.search(r"(\d+) numbers equal, (\d+) different", p.stdout)
    equal, different = (int(m[1]), int(m[2])) if m else (0, -1)
    if p.returncode or not m:
        print(name, system, "code", p.returncode, p.stdout[-600:], p.stderr[-600:], flush=True)
    return dict(setting=name, system=system, equal=equal, different=different)


with ThreadPoolExecutor(N) as pool:
    R = pd.DataFrame(pool.map(run, runs))
R.to_csv(OUT, index=False)
print(f"{R.setting.nunique()} settings, {len(R)} runs: {R.equal.sum()} numbers equal, {R.different.clip(lower=0).sum()} different, {(R.different < 0).sum()} runs without a result")
sys.exit(int((R.different != 0).any()))
