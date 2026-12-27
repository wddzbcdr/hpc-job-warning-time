"""Addendum Y2: evaluation of the models that were trained without the requested time (ac1_nolimit.py), by the same scripts as the main models.

AUROC against other units, "which job" and "when", and both tests with the final version of the library.
usage: ad2_nolimit_eval.py stampede|mira|theta SCORES_DIR OCC_DIR OUT_DIR"""
import os
import subprocess
import gc
import sys
from pathlib import Path

import pandas as pd

HERE = Path("/mnt/project-files/paper2/code")
SYS, DIR, OCC, OUT = sys.argv[1], sys.argv[2].rstrip("/") + "/", sys.argv[3], sys.argv[4].rstrip("/") + "/"
os.makedirs(OUT, exist_ok=True)


def run(name, args, pairs, stop=None):
    """execute a script of the main analysis with other folders and model names"""
    s = (HERE / name).read_text()
    if stop:
        s = s[:s.index(stop)]
    for old, new in pairs:
        assert old in s, (name, old)
        s = s.replace(old, new)
    space = {"__name__": "__main__"}
    sys.argv = [name] + args
    exec(compile(s, name, "exec"), space)
    return space


who = [("D+f'n1_{SYS}", f"{OUT!r}+f'n1_{{SYS}}")]
if SYS == "stampede":
    m2 = run("m2_select.py", ["0"], [("P+'m/score_*.npz'", f"{DIR!r}+'score_*.npz'"), ("for nm in ('usage','job','both')", "for nm in ('job','both')"),
                                     ("P+'m2_auc.csv'", f"{OUT!r}+'auc_stampede.csv'"), ("P+'m2_alerts.pkl'", f"{DIR!r}+'m2_alerts.pkl'")],
             stop="sp={k:spend(a)[1]")
    T = Path("/dev/shm/tables")
    new = Path(DIR + "tables")
    new.mkdir(exist_ok=True)
    for f in T.glob("stampede_*"):
        link = new / f.name
        if f.name != "stampede_alerts.parquet" and not link.exists():
            link.symlink_to(f)
    old = pd.read_parquet(T / "stampede_alerts.parquet")
    nodes = pd.read_parquet(T / "stampede_jobs.parquet").set_index("job").nodes
    parts = [old[old.model == "usage"]]                                  # this model never saw the requested time
    for part, c in (("cand", m2["cand"]), ("later", m2["later"])):
        for k, g in c.items():
            seed, b, model = k.split("|")
            parts.append(g[["t", "unit", "job"]].assign(part=part, seed=int(seed), budget=float(b), model=model, nodes=nodes.reindex(g.job.values).values))
    pd.concat(parts, ignore_index=True)[old.columns].to_parquet(new / "stampede_alerts.parquet")
    m2.clear()                                                            # the scores of all rows; the next step needs the memory
    gc.collect()
    print(subprocess.run([sys.executable, "-I", "/mnt/project-files/paper2/toolkit/examples/stampede.py", str(new), OUT], capture_output=True, text=True).stdout)
    run("n1_who_when.py", ["stampede"], who + [("P+'m/score_*.npz'", f"{DIR!r}+'score_*.npz'"), ("for nm in ('usage','job','both') for s in (0,1,2)", "for nm in ('job','both') for s in (0,1,2)")])
else:
    space = dict(SYS=SYS)
    s = (HERE / "l2_eval.py").read_text()
    head = "import sys, json, numpy as np, pandas as pd\nsys.path.insert(0,'/mnt/project-files/paper2/toolkit'); import jobclock as jc\n"
    body = s[s.index("rng=np.random.default_rng(0); A=[]"):s.index("n=last.inc.nunique()")].rstrip("; ")
    exec(compile(head + f"P={DIR!r}+{SYS + '_'!r}; z=np.load(P+'scores.npz'); HB=z['bins']; pos=pd.read_parquet(P+'pos.parquet'); say=lambda *x: print(*x,flush=True)\n"
                 + body.replace("P+'l2_auc.csv'", f"{OUT!r}+'auc_{SYS}.csv'"), "auc", "exec"), space)
    print(subprocess.run([sys.executable, str(HERE / "ad1_models_final.py"), SYS, DIR, OCC, f"{OUT}final_{SYS}.csv"], capture_output=True, text=True).stdout)
    run("n1_who_when.py", [SYS], who + [("P=f'{D}learn/{SYS}_'", f"P=f'{DIR}{{SYS}}_'"), ("for nm in ('job','hw','both') for s in (0,1,2)", "for nm in ('job','both') for s in (0,1,2)")])
