"""Do the delays and the choices depend on lost jobs whose loss is dated with weaker evidence?

Marconi100: the tests use 721 lost jobs. For most of them the failing node fell silent and came back with a new boot time. In some jobs
the node came back with the old boot time, and in others no silence was found and the recorded end stands in for the loss. The choices of
all standards are repeated without the first of these two groups, without the second, and without both, for the three training runs.
Theta: a job counts as lost if its record ends at most 10 minutes before the fatal processor error of one of its nodes. The choices are
repeated without the jobs whose record ends before the error.
usage: ah2_loss_dates.py TABLES OUT_DIR   (reads the list of lost jobs in results/ledger; writes loss_dates.csv and loss_dates_choice.csv)"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "toolkit"))
import jobclock as jc
T, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
led = pd.read_csv(ROOT / "results/ledger/marconi100_node_fail_jobs.csv", keep_default_na=False)
boot = led.new_boot_time_after_the_silence                                  # "yes", "no", or empty without a silence

# delays: medians over incidents of the median of the jobs of an incident
rows = []
minutes = lambda a, b: (pd.to_datetime(led[a]) - pd.to_datetime(led[b].where(led[b] != ""))).dt.total_seconds() / 60
led["end"] = minutes("recorded_end_utc", "loss_utc")
led["label"] = led.end + pd.to_numeric(led.label_minutes_after_recorded_end)
for name, keep in (("all jobs with a silence", boot != ""), ("only with a new boot time", boot == "yes")):
    d = led[keep].groupby("incident")[["end", "label"]].median()
    rows.append(dict(system="Marconi100", jobs_used=name, jobs=int(keep.sum()), incidents=len(d), end_after_loss=d.end.median(), label_after_loss=d.label.median(),
                     share_end_5_min_or_more=(d.end >= 5).mean(), share_end_15_min_or_more=(d.end >= 15).mean()))

H = pd.read_parquet(T / "theta_losses.parquet")
end = (H.E - H.S) / 60
H["incident"] = jc.incidents(H.S.values)
for name, keep in (("all", end > -np.inf), ("recorded end not before the loss", end >= 0)):
    d = end[keep].groupby(H.incident[keep]).median()
    rows.append(dict(system="Theta", jobs_used=name, jobs=int(keep.sum()), incidents=len(d), end_after_loss=d.median(),
                     share_end_5_min_or_more=(d >= 5).mean(), share_end_15_min_or_more=(d >= 15).mean()))
pd.DataFrame(rows).to_csv(OUT / "loss_dates.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))

# choices
L = pd.read_parquet(T / "marconi100_losses.parquet")
kind = L.record.map(dict(zip(led.record, boot)))
assert kind.notna().all() and ((kind != "") == L.by_heartbeat).all()
M = {"all": kind == kind, "without silences with the old boot time": kind != "no", "without losses dated by the recorded end": kind != "",
     "only silences with a new boot time": kind == "yes"}
later = lambda d: d[(d.m > 0) & (d.block >= 153)]
for name, keep in M.items():
    print(f"Marconi100, {name}: jobs {L[keep].record.nunique()}, incidents {L[keep].inc.nunique()}; later results: jobs {later(L[keep]).record.nunique()}, incidents {later(L[keep]).inc.nunique()}")
LISTS = [("marconi100", n, L[k], f"m100.py {{}} {{}} seed{j} 0", f"m100_choice_seed{j}_partner.csv") for n, k in M.items() for j in range(3)]
LISTS += [("theta", n, H.drop(columns="incident")[k], "alcf.py theta {} {}", "theta_choice.csv") for n, k in (("all", end > -np.inf), ("recorded end not before the loss", end >= 0))]

with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as tmp:

    def run(i):
        system, name, losses, command, result = LISTS[i]
        d, o = Path(tmp, f"tables{i}"), Path(tmp, f"out{i}")
        d.mkdir(), o.mkdir()
        for f in T.glob(system + "_*"):
            if f.name != system + "_losses.parquet":
                (d / f.name).symlink_to(f)
        losses.reset_index(drop=True).to_parquet(d / f"{system}_losses.parquet")
        program, *rest = command.format(d, o).split()
        more = ['{"scheme":"partner","name":"partner"}'] if system == "marconi100" else []
        r = subprocess.run([sys.executable, "-I", str(ROOT / "toolkit/examples" / program), *rest, *more], capture_output=True, text=True, env={**os.environ, "OMP_NUM_THREADS": "1"})
        if r.returncode:
            raise SystemExit(f"{system}, {name}: {r.stderr[-2000:]}")
        for x in r.stdout.splitlines():
            if x.startswith("interval"):
                print(f"{system}, {name}: {x}")
        return pd.read_csv(o / result).assign(system=system, losses=name)

    with ThreadPoolExecutor(int(os.environ.get("PROCESSES", "2"))) as pool:
        R = pd.concat(pool.map(run, range(len(LISTS))), ignore_index=True)

R = R[["system", "losses", "tag", "fold", "budget", "standard", "pick", "later", "expected", "saved", "spent", "checkpoints", "notifications"]]
R["pick"] = R.pick.fillna("none")
R.to_csv(OUT / "loss_dates_choice.csv", index=False)
key = ["system", "tag", "fold", "budget", "standard"]
full = R[R.losses == "all"].set_index(key).pick
for (system, name), g in R.groupby(["system", "losses"], sort=False):
    same = g.pick.values == full.loc[list(g[key].itertuples(index=False, name=None))].values if system == "marconi100" else g.pick.values == R[(R.system == system) & (R.losses == "all")].pick.values
    print(f"{system}, {name}: {int(same.sum())} of {len(g)} choices are the same as with all losses")
R["deployed"], R["net"] = R.pick != "none", R.saved - R.spent
print(R.groupby(["system", "losses", "tag", "standard"], sort=False, dropna=False)[["deployed", "later", "expected", "saved", "spent", "net"]].sum().round(1).to_string())
