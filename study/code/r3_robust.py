"""The selection with the final tests under other settings and with wrong loss times; every run is one call of an example of the toolkit.

Checkpoint cost and interval always come from the toolkit: the best interval before the later part for the cost of that run,
"factor" halves or doubles it, "hours" 1e9 means no scheduled checkpoints.
usage: r3_robust.py settings|shift TABLES OUT PROCESSES [TASK_TABLES]
The environment variable ONLY (for example "m100 ended15") restricts the runs to systems or settings with these names."""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "toolkit" / "examples"
what, tables, out, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
SETTINGS = [dict(name="base"), dict(name="unit", credit="unit"), dict(name="late5", late=5), dict(name="late30", late=30),
            dict(name="early60", early=60), dict(name="early180", early=180), dict(name="early1440", early=1440),
            dict(name="gap10", incident_gap=10), dict(name="gap60", incident_gap=60), dict(name="gap180", incident_gap=180),
            dict(name="merge30", merge=30), dict(name="merge120", merge=120), dict(name="phi10", share=0.1), dict(name="phi100", share=1.0),
            dict(name="never", hours=1e9), dict(name="half", factor=0.5), dict(name="double", factor=2),
            dict(name="Sminus5", shift_S=-5), dict(name="Splus5", shift_S=5), dict(name="Splus15", shift_S=15), dict(name="guard15", guard=15),
            # the record may be up to e minutes late: ask for 15 + e minutes and use e as guard, so that 15 real minutes are left
            dict(name="err5", late=20, guard=5), dict(name="err15", late=30, guard=15), dict(name="err30", late=45, guard=30)]
SHIFTS = (0, 3, 6, 9, 12, 14, 15, 16, 18, 21, 24, 27, 30)
if what == "settings":
    runs = [(s, x) for x in SETTINGS for s in ("m100", "stampede", "theta", "mira")]
    # another list of interrupted jobs (addendum Z): every job on a lost node of Marconi100; elsewhere only jobs whose record ended soon after the loss
    runs += [("m100", dict(name="lostnode", endpoint="lost node")), ("m100", dict(name="lostnode_nc", endpoint="lost node, not completed"))]
    runs += [(s, dict(name="ended15", ended_within=15)) for s in ("theta", "mira", "intrepid")]
    if len(sys.argv) > 5:                                                    # Mira with the lost task in place of the lost job (h4_mira_task_tables.py)
        runs.append(("mira", dict(name="task", tables=sys.argv[5])))
else:
    runs = [(s, dict(name=f"{p}S{x}", shift_S=x, **g)) for p, g in (("", {}), ("G15_", dict(guard=15)), ("G30_", dict(guard=30)))
            for x in SHIFTS for s in ("theta", "mira")]
    # times late by x minutes, but the evaluation knows this bound: it asks for 15 + x minutes and uses x as guard
    runs += [(s, dict(name=f"B{x}", shift_S=x, late=15 + x, guard=x)) for x in (5, 15, 30) for s in ("theta", "mira")]
only = os.environ.get("ONLY", "").split()
runs = [(s, x) for s, x in runs if not only or s in only or x["name"] in only]


def run(job):
    s, x = job
    x = dict(x)
    here = x.pop("tables", tables)
    head = {"m100": ["m100.py", here, out, "seed0", "0"], "stampede": ["stampede.py", here, out]}.get(s, ["alcf.py", s, here, out])
    t = time.time()
    with open(out / f"{s}_{x['name']}.log", "w") as log:
        c = subprocess.run([sys.executable, "-I", str(EX / head[0]), *map(str, head[1:]), json.dumps(x)], stdout=log, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")).returncode
    print(f"{s} {x['name']} code {c} {time.time() - t:.0f} s", flush=True)
    return c


with ThreadPoolExecutor(n) as pool:
    codes = list(pool.map(run, runs))
print("runs", len(codes), "failed", sum(c != 0 for c in codes))
sys.exit(any(codes))
