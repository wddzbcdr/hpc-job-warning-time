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
    return (f"{first} & {seed} & {r.deployed:.0f} of {r.choices:.0f} & {day} & {num(r.alerts)} & {num(r.checkpoints)} & "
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
                    lines.append(f"\\quad test 1 & \\multicolumn{{8}}{{l}}{{the same as jobs for {where}, otherwise nothing}}\\\\")
                    continue
            for r in q.itertuples():
                name = f"\\quad {STD[std]}" + (f", {r.budget:g} per day" if budget_column else "")
                lines.append(row(r, name, r.seed if system in ("m100", "stampede") else "--"))
            idle = sorted(set(s.seed) - set(q.seed)) if len(q) and not budget_column else []
            lines += [f"\\quad {STD[std]} & {x} & \\multicolumn{{7}}{{l}}{{nothing deployed}}\\\\" for x in idle]
        out.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{NAME[system]}}}}}\\\\")
        out += lines
        if none:
            words = {"events": "events", "jobs": "jobs", "test 1": "test 1", "tests 1 and 2": "tests 1 and 2"}
            out.append(f"\\quad {', '.join(words[k] for k in none)} & \\multicolumn{{8}}{{l}}{{nothing deployed}}\\\\")
    return out


if "selection" in sys.argv[3:] or len(sys.argv) == 3:
    src = "results/selection/by_budget.csv (ac4_table7.py)"
    write("choice", block(T[T.budget == 1]), src)
    write("budgets", block(T, True), src)


# ---------------------------------------------------------------- cost of failures and precautions
P = pd.read_csv(R / "policies" / "v6_policies_0.3_partner.csv").pivot(index="policy", columns="system", values="total")
H = pd.read_csv(R / "policies" / "v6_policies_0.3_partner.csv").groupby("system").hours.first()
SYSTEMS = ["Marconi100", "Stampede", "Mira", "Theta"]
LINES = [("no checkpoint", "No checkpoint"), ("every hour", "Checkpoint every hour"),
         ("best single interval", "Best single interval (" + ", ".join("none" if H[x] == float("inf") else f"{H[x]:g}" for x in SYSTEMS[:3]) + f" and {H['Theta']:g} hours)"), None,
         ("perfect warnings", "Warnings only, perfect"), ("warnings 0.4 0.5", "Warnings only, $r=0.4$, $p=0.5$"),
         ("warnings 0.4 0.05", "Warnings only, $r=0.4$, $p=0.05$"), ("warnings 0.1 0.5", "Warnings only, $r=0.1$, $p=0.5$"), None,
         ("best interval + perfect warnings", "Best interval and perfect warnings"),
         ("best interval + warnings 0.4 0.5", "Best interval and warnings, $r=0.4$, $p=0.5$"),
         ("best interval + warnings 0.4 0.05", "Best interval and warnings, $r=0.4$, $p=0.05$"),
         ("best interval + warnings 0.1 0.5", "Best interval and warnings, $r=0.1$, $p=0.5$")]
write("policies", ["\\midrule" if x is None else f"{x[1]} & " + " & ".join(f"{P.loc[x[0], s]:.2f}" for s in SYSTEMS) + "\\\\" for x in LINES],
      "results/policies/v6_policies_0.3_partner.csv (v6_policies.py)")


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
    lines.append(f"{name} & {mid:.1f} & {top:.1f} & {every(blocks)} & {pol['best single interval']:.2f} & {pol['best interval + perfect warnings']:.2f} & "
                 f"{B.loc['marconi100 ' + scheme, 'without']:.1f} & {B.loc['marconi100 ' + scheme, 'with_schedule']:.1f} & {100 * w['S']:.0f} & {100 * w['L']:.0f} & "
                 f"{num(sum(m[0] for m in money) / 3)} & {num(sum(m[1] for m in money) / 3)}\\\\")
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
            cells += ["" if (q := get(x[0], s, t)) is None else str(int(q.deployed)) for t in ("test 1", "tests 1 and 2")]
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
