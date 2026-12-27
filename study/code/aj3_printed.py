"""Some numbers of the paper come from scripts that only print. This runs those scripts again as they are, lets them write no file, and keeps what they print.
Needs the raw records or the reduced files made from them. usage: aj3_printed.py OUTDIR [NAME ...]"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
RUNS = dict(                                         # name of the log -> script and its arguments
    lisa_clock=("s2_lisa.py",), seren_clock=("a3_seren_clock.py",), mit_clock=("a4_mit_lag.py",), philly_clock=("p1_philly.py",), stampede_clock=("j1_clock.py", "S"),
    marconi100_silences=("s7_census.py",), stampede_restarts=("k3_restart.py",), stampede_memory=("k4_memcurve.py",), theta_signal=("t5_signal.py",), theta_requested_time=("n6_theta_left.py",), stampede_largest=("o2_why.py",), stampede_scored_rows=("aj5_scored_rows.py",), stampede_first_rules=("k1_stampede.py",),
    marconi100_label=("s1_label_vs_raw.py",), marconi100_memory=("aa0_quant.py",))
WRAPPER = """
import builtins, io, runpy, sys
import numpy as np, pandas as pd
read = builtins.open
def no_writing(file, mode="r", *a, **k):
    if set(mode) & set("wax+"):
        return io.BytesIO() if "b" in mode else io.StringIO()
    return read(file, mode, *a, **k)
builtins.open = no_writing
pd.DataFrame.to_parquet = pd.DataFrame.to_csv = pd.Series.to_csv = pd.DataFrame.to_pickle = lambda *a, **k: None
np.save = np.savez = np.savez_compressed = lambda *a, **k: None
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for name in sys.argv[2:] or RUNS:
    script = CODE / RUNS[name][0]
    p = subprocess.run([sys.executable, "-c", WRAPPER, str(script), *RUNS[name][1:]], capture_output=True, text=True, cwd="/", env={**os.environ, "OMP_NUM_THREADS": "1"})
    head = f"# {' '.join(RUNS[name])}, SHA-256 of the script {hashlib.sha256(script.read_bytes()).hexdigest()[:16]}, exit code {p.returncode}\n"
    (out / f"{name}.log").write_text(head + p.stdout + (p.stderr if p.returncode else ""))
    print(name, "exit code", p.returncode, flush=True)
