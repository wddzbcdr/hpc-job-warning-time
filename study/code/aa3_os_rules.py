"""Addendum X, step 3: fixed rules on the raw system readings as candidates of the standards that look at jobs, on Marconi100.

Blocks, budgets, tests, checkpoints and intervals are those of toolkit/examples/m100.py, whose definitions are reused.
A rule is judged on every interrupted job, because the readings do not depend on the published models. The number of
units is the mean number of nodes with readings. The event standard is left out: it is not known which nodes without a
job had readings.
usage: aa3_os_rules.py READINGS_DIR TABLES_DIR OUT_DIR     (READINGS_DIR: output of aa1_os_readings.py)"""
import glob
import json
import sys

import pandas as pd

readings, tables, out = sys.argv[1:4]
example = "/mnt/project-files/paper2/toolkit/examples/m100.py"
source = open(example).read()
__file__, sys.argv = example, [example, tables, out, "seed0"]
exec(source[:source.index("rows, cache = [], {}")])                      # blocks, lost_all, score, pick, outcome, ...

lost = lost_all                                                         # outcome() reads this name
nodes = read("job_rows").unit.nunique()
cover = [json.load(open(f))["cover"] for f in sorted(glob.glob(readings + "/*.done"))]        # share of the nodes with readings, by month
UNITS = int(round(nodes * sum(cover) / len(cover)))                     # score() and outcome() read this name
print("nodes with readings, mean over months:", UNITS, "of", nodes)
alarms = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(readings + "/*_alarms.parquet"))], ignore_index=True)
index = jc.JobIndex(read("job_rows"))
inside = lambda t, where: np.any([(t >= blocks.start[b]) & (t <= blocks.stop[b]) for b in where], axis=0)
length = blocks.days.to_dict()                                          # days with data
rules = {n: g[["unit", "t"]].sort_values("t", ignore_index=True) for n, g in alarms.groupby("rule", sort=False)}
rules = {n: (g, index.at(g)) for n, g in rules.items()}
part = lambda rule, where: tuple(x[inside(x.t.values, where)] for x in rules[rule])


def judge(table):
    chance = table.drop(columns=TESTS)
    return {"jobs": jc.choose(chance, family=1)[0], "test 1": jc.choose(chance)[0], "tests 1 and 2": jc.choose(table)[0]}


rows, scores = [], []
for f in FOLDS:
    seen = list(range(152, f))
    past = {n: part(n, seen) for n in rules}
    rate = {n: jc.notifications(v[0].t.values, W) / sum(length[b] for b in seen) for n, v in past.items()}
    table = score(past, lost[lost.block.isin(seen)], f)
    scores.append(jc.choose(table)[1].assign(fold=f, per_day=pd.Series(rate)))
    for b in BUDGETS:
        fit = [n for n in rules if len(past[n][0]) and rate[n] <= b]
        for standard, rule in (judge(table.loc[fit]) if fit else dict.fromkeys(("jobs", "test 1", "tests 1 and 2"))).items():
            rows.append(dict(fold=f, budget=b, candidates=len(fit), standard=standard, pick=rule or "none",
                             **outcome(part(rule, [f]) if rule else None, f)))
R = pd.DataFrame(rows)
R.to_csv(OUT / "rules_choice.csv", index=False)
pd.concat(scores).rename_axis("rule").reset_index().to_csv(OUT / "rules_scores.csv", index=False)
print(R.assign(deployed=R.pick != "none").groupby("standard", sort=False)[["deployed", "later", "expected", "saved", "spent"]].sum().round(2).to_string())
print(R[R.pick != "none"].groupby(["standard", "pick"]).size().to_string())

every = list(range(152, 159))
full = {n: part(n, every) for n in rules}
table = jc.choose(score(full, lost, 158))[1]
table["per_day"] = [jc.notifications(full[n][0].t.values, W) / sum(length.values()) for n in table.index]
table["alarms"] = [len(full[n][0]) for n in table.index]
table.to_csv(OUT / "rules_all.csv")
print(table[["alarms", "per_day", "hits", "expected", "p", "saved", "saved_low", "spent", "verdict"]].round(3).to_string())
