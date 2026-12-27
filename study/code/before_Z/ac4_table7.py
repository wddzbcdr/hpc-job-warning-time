"""Addendum Y8: what each standard deploys and what that does in the later period, at every budget, in the same units for all systems.

One row per system, standard, budget and seed: choices with a predictor, notifications per day, warnings (unit alerts), different incidents
warned in time (with the number expected from random units), checkpoints, node-hours saved, spent and their difference, with the 95% interval
of the difference from resampled weeks (ac3_net_bootstrap.py), and the means of the same warnings on random units (ab5_replay.py, "free").
Marconi100: sums over the six test blocks.
usage: ac4_table7.py FINAL_DIR NET_DIR REPLAY_DIR OUT.csv"""
import sys

import pandas as pd

final, net, replay, out = sys.argv[1:5]
SUM = ["later", "expected", "alerts", "notifications", "days", "checkpoints", "saved", "spent"]
rows = []
for system in ("m100", "stampede", "mira", "theta", "intrepid"):
    if system == "m100":
        d = pd.concat([pd.read_csv(f"{final}/m100_choice_seed{s}_partner_lost_node.csv").assign(seed=s) for s in (0, 1, 2)])
    else:
        d = pd.read_csv(f"{final}/{system}_choice.csv")
        if "seed" not in d:
            d["seed"] = 0
    d["deployed"] = (d.pick != "none").astype(int)
    d["choices"] = 1
    g = d.groupby(["standard", "budget", "seed"], sort=False)
    t = g[["choices", "deployed", *SUM]].sum().reset_index()
    t["pick"] = g.pick.agg(lambda x: " ".join(dict.fromkeys(x))).values
    t.insert(0, "system", system)
    t["per_day"] = t.notifications / t.days
    t["net"] = t.saved - t.spent
    n = pd.read_csv(f"{net}/net_later_{system}.csv") if system != "intrepid" else pd.DataFrame()
    if len(n):
        n["seed"] = n.seed.astype(str).str.replace("seed", "").astype(int) if "seed" in n else 0
        n = n.assign(budget=n.budgets.astype(str).str.split()).explode("budget").astype({"budget": float})
        t = t.merge(n[["standard", "seed", "budget", "net", "lo95_1w", "hi95_1w", "weeks_with_savings"]].rename(columns={"net": "net_weeks"}),
                    on=["standard", "seed", "budget"], how="left")
        bad = t[t.net_weeks.notna() & ((t.net_weeks - t.net).abs() > .01 * t.spent.clip(lower=1))]
        assert not len(bad), bad
    for s in t.seed.unique() if system != "intrepid" else []:
        r = pd.read_csv(f"{replay}/later_{system}{f'_seed{s}' if system == 'm100' else ''}_free.csv").dropna(subset=["random_hits"])
        if system in ("m100", "stampede"):                                   # choice: block|budget or seed|budget
            r[["first", "budget"]] = r.choice.str.split("|", expand=True)
            r = r if system == "m100" else r[r["first"].astype(int) == s]
        else:                                                                # choice: all budgets with the same rule
            r = r.assign(budget=r.choice.str.split()).explode("budget")
        q = r.astype({"budget": float}).groupby(["standard", "budget"])[["random_hits", "random_saved", "random_spent", "random_net"]].sum()
        for (std, b), x in q.iterrows():
            m = (t.standard == std) & (t.budget == b) & (t.seed == s)
            assert m.sum() == 1, (system, std, b, s)
            t.loc[m, x.index] = x.values
    rows.append(t)
R = pd.concat(rows, ignore_index=True)
R.to_csv(out, index=False)
pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 400, "display.max_colwidth", 30)
print(R[(R.budget == 1)].drop(columns=["choices", "days", "net_weeks"]).round(2).to_string(index=False))
