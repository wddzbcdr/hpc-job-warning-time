"""Writes the tables of the paper that are copied from result files, so that no number is typed by hand.
usage: make_tables.py RESULTS_DIR OUT_DIR     (OUT_DIR is paper/tables, read by the sections with \\input)"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

R, O = Path(sys.argv[1]), Path(sys.argv[2])
NAME = dict(m100="Marconi100", stampede="Stampede", mira="Mira", theta="Theta", intrepid="Intrepid")
STD = {"events": "events", "jobs": "jobs", "test 1": "test 1", "tests 1 and 2": "tests 1 and 2"}


def num(x, d=0):
    """1,234 or -1,234 with a math minus; no negative zero"""
    s = f"{Decimal(repr(round(abs(float(x)), 9))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP):,}"      # half up, as in the text
    return f"$-${s}" if x < 0 and float(s.replace(",", "")) != 0 else s


def write(name, lines, source):
    (O / f"{name}.tex").write_text(f"% written by make_tables.py from {source}; do not edit\n" + "\n".join(lines) + "\n")
    print(name, len(lines), "lines")


# ---------------------------------------------------------------- what each standard deploys
T = pd.read_csv(R / "selection" / "by_budget.csv")


def row(r, first, seed):
    lo, hi = (0, 0) if r.weeks_with_savings == 0 and r.spent == 0 else (r.lo95_1w, r.hi95_1w)
    interval = f" ({num(lo)} to {num(hi)})" if r.spent > 0 else ""
    chance = "0" if r.spent == 0 and pd.isna(r.random_hits) else num(r.random_hits, 1)
    net = "0" if r.spent == 0 and pd.isna(r.random_net) else num(r.random_net)
    day = f"{r.per_day:.2f}" if r.per_day >= .005 or r.per_day == 0 else "$<$0.01"
    return (f"{first} & {seed} & {r.deployed:.0f} of {r.choices:.0f} & {day} & {num(r.checkpoints)} & "
            f"{r.later:.0f} ({chance}) & {num(r.net)}{interval} & {net}\\\\")


def block(t, budget_column=False):
    out = []
    for system in ("m100", "stampede", "mira", "theta", "intrepid"):
        s = t[t.system == system]
        none = [k for k in STD if (s.standard == k).any() and not s[s.standard == k].deployed.any()]
        lines = []
        for std in STD:
            q = s[(s.standard == std) & (s.deployed > 0)]
            if std == "test 1" and len(q):                         # the same deployments as under "jobs" are not repeated
                j = s[(s.standard == "jobs") & (s.deployed > 0)]
                same = all(((j.seed == r.seed) & (j.budget == r.budget) & (j.alerts == r.alerts)).any() for r in q.itertuples())
                if same:
                    where = " and ".join(", ".join(f"{b:g}" for b in g.budget) + f" (seed {x})" if budget_column else f"seed {x}" for x, g in q.groupby("seed"))
                    lines.append(f"\\quad test 1 & \\multicolumn{{7}}{{l}}{{the same as jobs for {where}, otherwise nothing}}\\\\")
                    continue
            same = []                                              # neighbouring budgets with the same deployment share a row
            for r in q.itertuples():
                cells = row(r, "", r.seed if system in ("m100", "stampede") else "--")
                if budget_column and same and same[-1][1] == cells:
                    same[-1][0].append(r.budget)
                else:
                    same.append(([r.budget], cells))
            for budgets, cells in same:
                span = f"{budgets[0]:g}" + (f" to {budgets[-1]:g}" if len(budgets) > 1 else "")
                lines.append(f"\\quad {STD[std]}" + (f", {span} per day" if budget_column else "") + cells)
            idle = sorted(set(s.seed) - set(q.seed)) if len(q) and not budget_column else []
            lines += [f"\\quad {STD[std]} & {x} & \\multicolumn{{6}}{{l}}{{nothing deployed}}\\\\" for x in idle]
        out.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{NAME[system]}}}}}\\\\")
        out += lines
        if none:
            words = {"events": "events", "jobs": "jobs", "test 1": "test 1", "tests 1 and 2": "tests 1 and 2"}
            out.append(f"\\quad {', '.join(words[k] for k in none)} & \\multicolumn{{7}}{{l}}{{nothing deployed}}\\\\")
    return out


if "selection" in sys.argv[3:] or len(sys.argv) == 3:
    src = "results/selection/by_budget.csv (ac4_table7.py)"
    write("choice", block(T[T.budget == 1]), src)
    write("budgets", block(T, True), src)


# ---------------------------------------------------------------- cost of failures and precautions
P = pd.read_csv(R / "policies" / "v6_policies_0.3_partner.csv").pivot(index="policy", columns="system", values="total")
H = pd.read_csv(R / "policies" / "v6_policies_0.3_partner.csv").groupby("system").hours.first()
SYSTEMS = ["Marconi100", "Stampede", "Mira", "Theta", "Intrepid"]
LINES = [("no checkpoint", "No checkpoint"), ("every hour", "Checkpoint every hour"),
         ("best single interval", "Best single interval"), None,
         ("perfect warnings", "Warnings only, perfect"), ("warnings 0.4 0.5", "Warnings only, $r=0.4$, $p=0.5$"),
         ("warnings 0.4 0.05", "Warnings only, $r=0.4$, $p=0.05$"), ("warnings 0.1 0.5", "Warnings only, $r=0.1$, $p=0.5$"), None,
         ("best interval + perfect warnings", "Best interval and perfect warnings"),
         ("best interval + warnings 0.4 0.5", "Best interval and warnings, $r=0.4$, $p=0.5$"),
         ("best interval + warnings 0.4 0.05", "Best interval and warnings, $r=0.4$, $p=0.05$"),
         ("best interval + warnings 0.1 0.5", "Best interval and warnings, $r=0.1$, $p=0.5$")]
SAVING = pd.read_csv(R / "policies" / "interval_saving.csv").query("share == 0.3").set_index("system")
its = lambda s: "none" if SAVING.hours[s] == float("inf") else f"{num(100 * SAVING.saving[s])} ({num(100 * SAVING.low[s])}--{num(100 * SAVING.high[s])})"
lines = ["\\midrule" if x is None else f"{x[1]} & " + " & ".join(f"{P.loc[x[0], s]:.2f}" for s in SYSTEMS) + "\\\\" for x in LINES]
lines.insert(3, "\\quad its hours & " + " & ".join("none" if H[s] == float("inf") else f"{H[s]:g}" for s in SYSTEMS) + "\\\\")
lines.insert(4, "\\quad its saving in percent & " + " & ".join(its(s.lower()) for s in SYSTEMS) + "\\\\")
write("policies", lines, "results/policies/v6_policies_0.3_partner.csv (v6_policies.py), interval_saving.csv (v9_interval_saving.py)")


# ---------------------------------------------------------------- warnings on random units
def rates(family, mode):
    """(events, jobs, test 1, worst choice of test 1, both tests, ratio); lists over seeds"""
    f = [R / "replay" / f"false_{x}_{mode}.csv" for x in ([f"m100_seed{i}" for i in range(3)] if family == "m100" else [family])]
    f = [x for x in f if x.exists()]
    out = []
    for x in f:
        d = pd.read_csv(x).set_index("standard")
        z = pd.read_csv(str(x).replace("false_", "real_"))
        out.append([d.per_choice.get("events"), d.per_choice["jobs"], d.per_choice["test 1"], d.worst["test 1"], d.per_choice["tests 1 and 2"], z.random_hits.sum() / z.lam.sum()])
    return out


def span(v, fmt):
    v = [x for x in v if x is not None and not pd.isna(x)]
    if not v:
        return "--"
    a, b = fmt(min(v)), fmt(max(v))
    return a if a == b else f"{a} to {b}"


pct = lambda x: "0" if x == 0 else ("$<$0.1" if x < .0005 else f"{100 * x:.1f}" if x < .0995 else f"{100 * x:.0f}")
lines = []
for fam, name in (("m100", "Marconi100, models"), ("stampede", "Stampede, models"), ("mira", "Mira, rules"), ("mira_models", "Mira, models"), ("theta", "Theta, rules"),
                  ("theta_models", "Theta, models"), ("intrepid", "Intrepid, rules")):
    for mode, word in (("free", "one by one"), ("rack", "racks together")):
        r = rates(fam, mode)
        if r:
            c = list(zip(*r))
            lines.append(f"{name if mode == 'free' else ''} & {word} & " + " & ".join(span(c[i], pct) for i in range(5)) + " & " + span(c[5], lambda x: f"{x:.2f}") + "\\\\")
write("replays", lines, "results/replay/false_*.csv and real_*.csv (ab5_replay.py)")


# ---------------------------------------------------------------- the effective lead by clock
L_ = pd.read_csv(R / "effective" / "w1_effective_lead.csv").set_index(["system", "clock", "lead"]).sort_index()
lines = []
for s in ("m100", "mira", "theta"):
    for k, word in (("S", "loss"), ("E", "recorded end"), ("L", "label")):
        if (s, k) in L_.index.droplevel("lead"):
            q = [L_.loc[(s, k, x)] for x in (5, 15, 30, 60, 120)]
            lines.append(f"{NAME[s] if k == 'S' else ''} & {word} & " + " & ".join(f"{num(100 * v.reached)} ({num(100 * v.lo)}--{num(100 * v.hi)})" for v in q) + "\\\\")
write("effective", lines, "results/effective/w1_effective_lead.csv (w1_effective_lead.py)")


# ---------------------------------------------------------------- three ways to store checkpoints on Marconi100
S = pd.read_csv(R / "audit" / "m100_schemes.csv").query("what == 'minutes of one checkpoint: median, largest'").set_index("scheme")
I = pd.read_csv(R / "audit" / "intervals.csv").query("system == 'marconi100'").set_index(["scheme", "data"]).best
B = pd.read_csv(R / "policies" / "v8_breakeven.csv").query("share == .3").set_index("system")
W = pd.read_csv(R / "effective" / "w1_effective_lead.csv"), pd.read_csv(R / "effective" / "w1_effective_lead_shared.csv"), pd.read_csv(R / "effective" / "w1_effective_lead_local.csv")
lines = []


def every(blocks):
    """intervals of the test blocks: 16, 8--16, none, or 16 or none"""
    v = sorted({x for x in blocks if x < float("inf")})
    word = "" if not v else f"{v[0]:.0f}" if len(v) == 1 else f"{v[0]:.0f}--{v[-1]:.0f}"
    return word if len(v) and max(blocks) < float("inf") else (word + " or none").replace("  ", " ").strip() if word else "none"


for k, (scheme, name) in enumerate((("partner", "Partner copy"), ("shared", "Shared file system"), ("local", "Local copy only"))):
    mid, top = S.value[scheme], S.hi[scheme]
    blocks = [I[(scheme, f"before block {b}")] for b in range(153, 159)]
    pol = pd.read_csv(R / "policies" / f"v6_policies_0.3_{scheme}.csv").query("system == 'Marconi100'").set_index("policy").total
    w = W[k].query("system == 'm100' and lead == 15").set_index("clock").reached
    money = []
    for seed in range(3):
        d = pd.read_csv(R / "final4" / f"m100_choice_seed{seed}_{scheme}.csv")
        assert not (d[d.standard != "events"].pick != "none").any()                  # every other standard deploys nothing
        e = d[d.standard == "events"]
        money.append((e.saved.sum(), e.spent.sum()))
    lines.append([f"{mid:.1f}", f"{top:.1f}", every(blocks), f"{pol['best single interval']:.2f}", f"{pol['best interval + perfect warnings']:.2f}",
                  f"{B.loc['marconi100 ' + scheme, 'without']:.1f}", f"{B.loc['marconi100 ' + scheme, 'with_schedule']:.1f}", f"{100 * w['S']:.0f}", f"{100 * w['L']:.0f}",
                  num(sum(m[0] for m in money) / 3), num(sum(m[1] for m in money) / 3)])
names = ["Checkpoint of the lost jobs in minutes: median", "\\quad longest", "Best single interval in hours",
         "Failures and checkpoints in percent of the node-hours", "\\quad with perfect warnings added", "Precision that pays in percent: no schedule",
         "\\quad on top of the best interval", "Incidents reached in percent: loss", "\\quad label",
         "Event standard, later node-hours: saved", "\\quad spent"]
lines = [f"{name} & " + " & ".join(cells) + "\\\\" for name, *cells in zip(names, *lines, strict=True)]
write("schemes", lines, "results/audit/m100_schemes.csv, intervals.csv, results/policies/, results/effective/ and results/final4/")


# ---------------------------------------------------------------- the selection under other settings
ROWS = [("base", "Setting of the paper"), ("late5", "Window ends 5 minutes before the loss"), ("late30", "Window ends 30 minutes before the loss"),
        ("early60", "Window begins 60 minutes before the loss"), ("early180", "Window begins 3 hours before the loss"),
        ("early1440", "Window begins 24 hours before the loss"), ("gap10", "Incidents merged within 10 minutes"), ("gap60", "Incidents merged within 60 minutes"),
        ("gap180", "Incidents merged within 3 hours"), ("merge30", "Notifications merged within 30 minutes"), ("merge120", "Notifications merged within 2 hours"),
        ("phi10", "Checkpoint of 10\\% of the memory"), ("phi100", "Checkpoint of all memory"), ("never", "No checkpoints without a warning"),
        ("half", "Half the interval"), ("double", "Twice the interval"), ("task", "Mira: lost task instead of lost job"),
        ("ended15", "Only jobs that ended within 15 minutes of the loss"), ("lostnode", "Marconi100: every job on a lost node"), ("lostnode_nc", "Marconi100: the same without completed jobs"),
        ("unit", "First version of the tests"), None,
        ("Sminus5", "Loss times 5 minutes earlier"), ("Splus5", "Loss times 5 minutes later"), ("Splus15", "Loss times 15 minutes later"), None,
        ("guard15", "Guard of 15 minutes"), ("err5", "Records up to 5 minutes late: 20 minutes ahead, guard 5"),
        ("err15", "Records up to 15 minutes late: 30 minutes ahead, guard 15"), ("err30", "Records up to 30 minutes late: 45 minutes ahead, guard 30")]
f = R / "robust" / "summary.csv"
if f.exists() and "expected_at_max" in pd.read_csv(f, nrows=1):
    Q = pd.read_csv(f).set_index(["setting", "system", "standard"])
    get = lambda n, s, t: Q.loc[(n, s, t)] if (n, s, t) in Q.index else None
    warned = lambda q: "" if q is None else f"{q.later:.0f} ({q.expected:.1f})"
    lines = []
    for x in ROWS:
        if x is None:
            lines.append("\\midrule")
            continue
        cells = [warned(get(x[0], "m100", "events"))]
        for s in ("m100", "mira", "theta", "stampede"):
            one, both = (get(x[0], s, t) for t in ("test 1", "tests 1 and 2"))
            assert one is None or both.deployed in (0, one.deployed), (x[0], s)          # the caption says what the star means
            cells.append("" if one is None else f"{one.deployed:.0f}" + ("*" if both.deployed else ""))
        cells.append(warned(get(x[0], "stampede", "test 1")))
        lines.append(f"{x[1]} & " + " & ".join(cells) + "\\\\")
    write("robust", lines, "results/robust/summary.csv (r3_robust.py, r4_robust_table.py)")


# ---------------------------------------------------------------- learned models with and without the requested time
f = R / "learned" / "nolimit" / "n4_excess.csv"
if f.exists():
    auc = {("with", "mira"): "learned/mira_l2_auc.csv", ("with", "theta"): "learned/theta_l2_auc.csv", ("with", "stampede"): "stampede/m2_auc.csv",
           **{("without", s): f"learned/nolimit/auc_{s}.csv" for s in ("mira", "theta", "stampede")}}
    auc = {k: pd.read_csv(R / v).query("period == 'later'").groupby("model").auc.mean() for k, v in auc.items()}
    X = {"with": pd.read_csv(R / "learned" / "n4_excess.csv"), "without": pd.read_csv(f)}
    X = {k: v[v.period == "later"].set_index(["run", "model"]) for k, v in X.items()}
    sign = lambda x, d=2: ("$-$" if round(x, d) < 0 else "") + f"{abs(x):.{d}f}"
    ci = lambda q, c: f"{sign(q[c])} ({sign(q[c + '_lo'])} to {sign(q[c + '_hi'])})"
    lines = []
    for s in ("stampede", "mira", "theta"):
        for m, word in (("both", "both groups"), ("job", "job")):
            a, b = X["with"].loc[(s, m)], X["without"].loc[(s, m)]
            lines.append(f"{NAME[s] if m == 'both' else ''} & {word} & {auc['with', s][m]:.2f} & {auc['without', s][m]:.2f} & {a.who:.2f} & {b.who:.2f} & {ci(a, 'excess')} & {ci(b, 'excess')}\\\\")
    write("nolimit", lines, "results/learned/{mira,theta}_l2_auc.csv, n4_excess.csv, nolimit/ and results/stampede/m2_auc.csv")

# --- positive control on Marconi100: how often each standard selects a predictor of known value
CT = pd.concat([pd.read_csv(R / f"control/m100_partner_seed{s}.csv").assign(seed=s) for s in range(3)])
CT = CT.assign(useful=CT.pick == "useful", useless=CT.pick == "useless").groupby(["recall", "standard", "seed"])[["useful", "useless", "later"]].mean().groupby(["recall", "standard"]).mean()
share = lambda r, k, c: f"{num(100 * CT.loc[(r, k), c])}\\%"
write("control", [" & ".join([str(r), share(r, "events", "useful"), share(r, "events", "useless"), num(CT.loc[(r, "events"), "later"], 2), share(r, "test 1", "useful"),
                              share(r, "tests 1 and 2", "useful"), share(r, "tests 1 and 2", "useless"), num(CT.loc[(r, "tests 1 and 2"), "later"], 2)]) + "\\\\" for r in (.1, .2, .4, .8)],
      "results/control/m100_partner_seed{0,1,2}.csv (toolkit/examples/m100.py)")


# --- the same control with the false warnings of the real predictors (plan AI)
if list((R / "control").glob("m100_false*_seed*.csv")):
    MX = pd.concat([pd.read_csv(f).assign(seed=f.stem[-1]) for f in sorted((R / "control").glob("m100_false*_seed*.csv"))])
    MX["net"] = MX.saved - MX.spent

    def mixed(first, d):
        k = {s: g for s, g in d.groupby("standard")}
        share = lambda s, what="useful": (lambda v: num(v, 1 if 0 < v < .95 else 0))(100 * (k[s].pick == what).mean())
        right = 100 * k["always the useful one"].groupby("budget").right.mean()
        digits = lambda x: 1 if x < 1.95 else 0
        r = num(right.iloc[0], digits(right.iloc[0])) if len(right) == 1 else f"{num(right.min(), digits(right.min()))}--{num(right.max(), digits(right.max()))}"
        net = lambda s: num(k[s].net.mean())
        return (" & ".join([first, r, share("events"), share("events", "useless"), share("test 1"), share("test 1 and point estimate"), share("tests 1 and 2")]) + "\\\\",
                " & ".join([first, *(net(s) for s in ("always the useful one", "events", "test 1", "test 1 and point estimate", "tests 1 and 2"))]) + "\\\\")

    recalls = [mixed(f"\\quad recall {r}", MX[MX.recall == r]) for r in (.1, .2, .4, .8)]
    budgets = [mixed(f"\\quad {b:g} per day", MX[(MX.recall == .4) & (MX.budget == b)]) for b in (.5, 1, 2, 5)]
    for i, (name, columns) in enumerate((("mixed", 7), ("mixed_net", 6))):
        write(name, [f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\emph{{By recall, over all four budgets}}}}\\\\"] + [x[i] for x in recalls]
              + ["\\addlinespace", f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\emph{{At a recall of 0.4, by budget}}}}\\\\"] + [x[i] for x in budgets],
              "results/control/m100_false{A,B,C}_seed{0,1,2}.csv (toolkit/examples/m100.py)")

# ---------------------------------------------------------------- GRAAFE on Marconi100
if (R / "graafe" / "choice_summary.csv").exists():
    K = pd.read_csv(R / "graafe" / "racks.csv")
    K.loc[K.g24_seen_theirs.isna(), "state_theirs"] = float("nan")      # one released file does not fit its rack
    med = lambda c: f"{num(K[c].median(), 2)} ({num(K[c].quantile(.1), 2)}--{num(K[c].quantile(.9), 2)})"
    lines = [f"released, 6 hours & first 80\\% of the rows & {med('g24_seen_theirs')} & {med('state_theirs')} & {med('g24_seen_normal')}\\\\"]
    for f, when in ((152, "before September 2020"), (153, "before January 2021"), (155, "before September 2021"), (156, "before January 2022")):
        lines.append(f"trained again, 1.5 hours & {when} & {med(f'g6_{f}_auc_all')} & {med(f'g6_{f}_state')} & {med(f'g6_{f}_auc_normal')}\\\\")
    write("graafe_label", lines, "results/graafe/racks.csv (aq1_graafe.py, aq2_graafe_eval.py)")
    G = pd.read_csv(R / "graafe" / "choice_summary.csv")
    G = G[G.scores == "machine"].groupby(["competitors", "standard"])[["choices", "deployed", "graafe", "later", "expected", "saved", "spent"]].mean()
    lines = []
    for c, title in (("alone", "GRAAFE alone"), ("with", "GRAAFE and the three predictors of our audit, mean of three seeds")):
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{title}}}}}\\\\")
        for s in STD:
            r = G.loc[(c, s)]
            d = 0 if c == "alone" else 1
            lines.append(f"\\quad {s} & {num(r.deployed, d)} of {r.choices:.0f} & {num(r.graafe, d)} & {num(r.later, d)} ({num(r.expected, 1)}) & {num(r.saved)} & {num(r.spent)}\\\\")
    write("graafe_choice", lines, "results/graafe/choice_summary.csv (aq4_graafe.sh)")
