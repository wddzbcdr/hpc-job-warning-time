"""Compares the lists of lost jobs that the other programs in this folder made with the stored lists in results/ledger/.

usage: compare.py OUT.csv SYSTEM=WORK [SYSTEM=WORK ...]
       SYSTEM: mira intrepid theta stampede marconi100; WORK: the folder where the program wrote its list
Prints and writes one row per list: jobs in both, jobs in only one, the largest difference of the times in seconds, the number of
jobs with another number of nodes or another unit, and whether the incidents group the same jobs. Also writes differences.csv in
the same folder: the entries that only one list has, and those in both whose times differ by a second or more or that only one
program dates."""
import sys
from pathlib import Path

import pandas as pd

LEDGER = Path(__file__).resolve().parents[2] / "results/ledger"
out, where = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
rows, different = [], []


def entry(name, r):
    """one line of differences.csv; the times are those of the stored list, or of the second one where the stored list has none"""
    r = {k: v for k, v in r.items() if pd.notna(v)}
    pick = lambda *names: next((r[n] for n in names if n in r), "")
    time = lambda *names: pd.NaT if pick(*names) == "" else pd.to_datetime(pick(*names))
    a, b, c = time("start_utc", "job_start_utc", "start"), time("recorded_end_utc", "end"), time("bill_loss_utc", "work_loss", "loss_utc", "loss")
    different.append(dict(list=name, kind=r["kind"], job_id=r["job_id"], node=pick("node"), start_utc=a, recorded_end_utc=b, loss_utc=c,
                          run_s=(b - a).total_seconds(), loss_before_end_s=(b - c).total_seconds(), loss_difference_s=r["loss_difference_s"]))


def compare(name, stored, second, times, equal, groups, key=("job_id",)):
    """times, equal, groups: pairs of columns (stored, second)"""
    m = stored.merge(second, on=list(key), how="outer", indicator=True, suffixes=("", "_2"))
    both = m[m._merge == "both"]
    col = lambda c: both[c + "_2"] if c + "_2" in both and c in stored else both[c]
    row = dict(list=name, stored=len(stored), second=len(second), both=len(both), only_stored=int((m._merge == "left_only").sum()), only_second=int((m._merge == "right_only").sum()))
    d = [(pd.to_datetime(both[a]) - pd.to_datetime(col(b))).dt.total_seconds().abs() for a, b in times]
    row["largest_difference_s"] = max(x.max() for x in d)
    row["dated_in_only_one"] = sum(int((both[a].isna() != col(b).isna()).sum()) for a, b in times)
    row["other_values"] = sum(int((both[a].astype(float) != col(b).astype(float)).sum()) for a, b in equal)
    row["same_incidents"] = all(both.groupby(a)[b if b not in stored else b + "_2"].nunique().max() == 1 == both.groupby(b if b not in stored else b + "_2")[a].nunique().max() for a, b in groups)
    row["incidents"] = second[groups[0][1]].nunique()
    rows.append(row)
    print(pd.Series(row).to_string(), "\n", flush=True)
    far = pd.concat(d, axis=1).max(axis=1) >= 1
    undated = pd.concat([both[a].isna() != col(b).isna() for a, b in times], axis=1).any(axis=1)
    for r in m[m._merge != "both"].assign(kind=lambda x: x._merge.map({"left_only": "only stored", "right_only": "only second"}), loss_difference_s="").to_dict("records"):
        entry(name, r)
    for r in both[far].assign(kind="both, other time", loss_difference_s=pd.concat(d, axis=1).max(axis=1)[far]).to_dict("records"):
        entry(name, r)
    for r in both[undated].assign(kind="both, dated by one program", loss_difference_s="").to_dict("records"):
        entry(name, r)
    return m


read = lambda s, name=None: pd.read_csv(f"{where[s]}/second_{name or s}.csv")
usual = [("loss_utc", "loss"), ("start_utc", "start"), ("recorded_end_utc", "end")]
for s in ("mira", "intrepid", "theta"):
    if s in where:
        a = pd.read_csv(LEDGER / f"{s}_jobs.csv")
        same = {"mira": [("nodes", "nodes"), ("event_record", "record"), ("task_id", "task")], "intrepid": [("nodes", "nodes")], "theta": [("nodes", "nodes"), ("node", "node")]}[s]
        compare(s, a, read(s), usual, same, [("incident", "incident")])
if "stampede" in where:
    a, b = pd.read_csv(LEDGER / "stampede_jobs.csv"), read("stampede")
    k = ["job_id", "start_utc", "recorded_end_utc"]
    compare("stampede, known lost node", a[a.test1_loss_utc.notna()][k + ["test1_loss_utc", "test1_incident"]], b[b.loss.notna()][["job_id", "start", "end", "loss", "incident"]],
            [("test1_loss_utc", "loss")] + usual[1:], [], [("test1_incident", "incident")])
    m = compare("stampede, lost work", a[a.bill_loss_utc.notna()][k + ["bill_loss_utc", "bill_incident"]], b[b.work_loss.notna()][["job_id", "start", "end", "work_loss", "work_incident"]],
                [("bill_loss_utc", "work_loss")], [], [("bill_incident", "work_incident")])
    print(m[m._merge != "both"].to_string())
if "marconi100" in where:
    a, b = pd.read_csv(LEDGER / "marconi100_node_fail_jobs.csv"), read("marconi100")
    a["start"], a["end"] = a.start_utc, a.recorded_end_utc
    m = compare("marconi100, ended as NODE_FAIL", a, b, [("loss_utc", "loss")], [], [("incident", "incident")], key=("job_id", "start", "end"))
    print(m[m._merge != "both"][["job_id", "start", "end", "_merge"]].to_string())
    a, b = pd.read_csv(LEDGER / "marconi100_lost_nodes.csv"), read("marconi100", "marconi100_lost_node")
    a["start"], a["loss"] = a.job_start_utc, a.loss_utc
    m = compare("marconi100, every job on a lost node", a, b, [("recorded_end_utc", "end")], [], [("incident", "incident")], key=("job_id", "start", "node", "loss"))
    print(m[m._merge != "both"][["job_id", "start", "node", "loss", "_merge"]].to_string())
pd.DataFrame(rows).to_csv(out, index=False)
pd.DataFrame(different).to_csv(Path(out).with_name("differences.csv"), index=False)
