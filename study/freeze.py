"""Writes the two lists that describe the frozen version of the package.

results/SOURCES.csv   every result file that the paper reads (text, tables, figures), the script that made it, what this
                      script needs, and whether reproduce.sh computes the file again from data/tables
MANIFEST.sha256       checksum of every file of the package except backups, caches, copies of intermediate files
                      (data/inputs, data/alcf_reduced) and an old draft; the results that later ones replaced are included
usage: freeze.py            (run after check_numbers.py has no open point)
       freeze.py verify     compares the files with MANIFEST.sha256
In the public copy, which has no manuscript, only the manifest is written; results/SOURCES.csv stays as it is."""
import contextlib
import hashlib
import io
import os
import re
import runpy
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
SKIP = ("__pycache__", ".pytest_cache", "results/superseded/_new/", "results/superseded/paper_0626/", "data/alcf_reduced/", "data/inputs/", "MANIFEST.sha256", ".saved", ".npy", ".git/")

# pattern of the file under results/ -> script, what it needs, computed again by reproduce.sh
TABLES, RAW = "data/tables", "raw records"
RULES = [
    (r"final4/", "toolkit/examples/{m100,alcf,stampede}.py (code/af2_final.sh)", TABLES, True),
    (r"robust/summary|shift/summary", "code/r4_robust_table.py", TABLES, True),
    (r"robust/", "code/r3_robust.py settings", TABLES, True),
    (r"shift/", "code/r3_robust.py shift", TABLES, True),
    (r"control/m100_partner", "toolkit/examples/m100.py, 50 repetitions", TABLES, True),
    (r"control/m100_false", "toolkit/examples/m100.py, setting false, 10 repetitions", TABLES, True),
    (r"control/g(5|6)_", "code/g5_control.py, g6_power.py", RAW, False),
    (r"control/g(10|11|12)_", "code/g10_state_matched.py, g11_control_alcf.py, g12_family.py", RAW, False),
    (r"audit/(intervals|m100_schemes)\.csv", "code/ab2_intervals.py", TABLES, True),
    (r"audit/intervals_all", "code/ag2_intervals_all.py", TABLES, True),
    (r"audit/second_program", "verify/second_implementation.py", TABLES, True),
    (r"audit/power_error", "code/ab7_power_error.py", RAW, False),
    (r"audit/fresco_direction", "code/ab1_fresco_direction.py", RAW, False),
    (r"audit/(time_run|views)", "code/ac5_checks.py", "results/ledger, results/views", True),
    (r"net/", "code/ac3_net_bootstrap.py", TABLES, True),
    (r"selection/distinct", "code/ac6_distinct.py", TABLES, True),
    (r"selection/by_budget", "code/ac4_table7.py", "data/tables, results/replay", True),
    (r"policies/v6", "code/v6_policies.py", TABLES, True),
    (r"policies/v7", "code/v7_months.py", TABLES, True),
    (r"policies/v8", "code/v8_breakeven.py", TABLES, True),
    (r"policies/interval_saving", "code/v9_interval_saving.py", TABLES, True),
    (r"policies/breakeven_interval", "code/v10_breakeven_interval.py", TABLES, True),
    (r"timeshift/time_shift", "code/ag1_time_shift.py", TABLES, True),
    (r"timeshift/before", "code/ag5_before_outages.py", TABLES, True),
    (r"timeshift/", "code/ag3_outages.py", TABLES, True),
    (r"replay/auroc", "code/ab6_auroc_replay.py", RAW, False),
    (r"replay/best_mira", "code/ab7_best_rule.py", RAW, False),
    (r"replay/", "code/ab4_occupancy.py, ab5_replay.py", RAW, False),
    (r"anyunit/p2_m100_total", "code/ag4_total_change.py", "data/tables, results/replay", True),
    (r"anyunit/p2_", "code/p2_ledger.py", RAW, False),
    (r"anyunit/(m100|mira|theta|stampede)_", "code/p1_anyunit_{m100,alcf,stampede}.py", RAW, False),
    (r"anyunit/q2_m100_shift", "code/ao2_shift_m100.py", TABLES, True),
    (r"anyunit/q2_", "code/q2_controls.py", RAW, False),
    (r"anyunit/q3", "code/q3_auroc_choice.py, q3b_auroc_bill.py", RAW, False),
    (r"anyunit/r1_", "code/r1_nextjob.py", RAW, False),
    (r"netop/u1", "code/u1_net.py", TABLES, True),
    (r"netop/saving_jobs", "code/aj4_saving_jobs.py", "data/tables, results/netop", True),
    (r"netop/u3", "code/u3_net_null.py", RAW, False),
    (r"netop/u4", "code/u4_big_budget.py", RAW, False),
    (r"netop/x5", "code/x5_history_rank.py", TABLES, True),
    (r"intrepid/", "code/y1_intrepid.py to y4_intrepid_tables.py", RAW, False),
    (r"ledger/", "code/ac2_ledger.py", RAW, False),
    (r"checks/no_future", "code/ae1_no_future.py", RAW, False),
    (r"checks/sample_minutes", "code/ae2_sample_minutes.py", RAW, False),
    (r"checks/timelimit", "code/ae3_timelimit.py", RAW, False),
    (r"checks/mira_partitions", "code/al1_mira_partitions.py", RAW, False),
    (r"checks/places", "code/al2_places.py", RAW, False),
    (r"checks/gaps", "code/an4_gaps.py", RAW, False),
    (r"checks/m100_weeks", "code/ao3_weeks_kept.py", "data/tables, results/quality2.parquet of the repository hpc-label-audit", False),
    (r"checks/m100_places", "code/al4_m100_places.py", RAW, False),
    (r"checks/mira_zero_nodes", "code/al3_mira_zero_nodes.py", RAW, False),
    (r"checks/jobs_of_warnings", "verify/second_warnings/jobs.py", RAW, False),
    (r"checks/theta_(split_messages|named_jobs)", "verify/second_warnings/theta_split.py", RAW, False),
    (r"checks/theta_cut_lists", "code/ah1_theta_cut_lists.py", RAW, False),
    (r"checks/loss_dates", "code/ah2_loss_dates.py", "data/tables, results/ledger", True),
    (r"checks/plan_hashes", "code/aj1_plan_hashes.py", "PROTOCOL_v1*.md, RESEARCH_LOG.md", True),
    (r"checks/second_events", "verify/second_events.py", TABLES, True),
    (r"checks/second_who_when", "verify/second_who_when.py", RAW, False),
    (r"audit/bounds", "verify/bounds.py", "nothing", True),
    (r"checks/second_leads_costs", "verify/second_leads_costs.py", "data/tables, results/ledger, results/{clock,effective,policies}", True),
    (r"checks/event_window", "code/am1_event_window.py", TABLES, True),
    (r"checks/second_lists", "verify/second_lists/", RAW, False),
    (r"checks/second_(inputs|scores)", "code/an1_input_rows.py, verify/second_inputs.py, second_inputs_stampede.py, second_scores.py", RAW, False),
    (r"checks/second_stampede_delay", "verify/second_stampede_delay.py", "results/ledger", True),
    (r"checks/second_control", "verify/second_control.py", "data/tables, results/control", True),
    (r"checks/second_mixed_control", "verify/second_mixed_control.py", "data/tables, results/control", True),
    (r"checks/second_replays", "verify/second_replays.py", "data/tables, results/replay", True),
    (r"checks/second_model_replays", "verify/second_model_replays.py, one run per family and rule", RAW, False),
    (r"checks/second_random_nodes", "verify/second_random_nodes.py", RAW, False),
    (r"checks/second_months", "verify/second_months.py", TABLES, True),
    (r"checks/second_shift", "verify/second_shift.py", "data/tables, results/final4", True),
    (r"checks/second_clock_error", "verify/second_clock_error.py", "data/tables, results/shift", True),
    (r"checks/second_next", "verify/second_next.py", RAW, False),
    (r"checks/second_intervals", "verify/second_intervals.py", RAW, False),
    (r"checks/second_history", "verify/second_history.py", TABLES, True),
    (r"checks/second_variants", "verify/second_variants.py", "data/tables, data/tables_mira_task, results/robust", True),
    (r"checks/theta_last_number", "code/an2_theta_last_number.py", RAW, False),
    (r"checks/(inputs|messages)_over_time|checks/stampede_readings", "code/an3_inputs_over_time.py", RAW, False),
    (r"checks/second_warnings", "verify/second_warnings/", RAW, False),
    (r"checks/mira_log_format", "verify/second_warnings/mira_log_format.py", RAW, False),
    (r"checks/field_values", "code/ak3_field_values.py", RAW, False),
    (r"checks/periods", "code/aj6_periods.py", RAW, False),
    (r"checks/graafe_same_rules", "verify/graafe_same_rules.py", RAW, False),
    (r"checks/second_graafe", "verify/second_graafe.py", RAW, False),
    (r"graafe/(released_tests|choice)", "code/aq3_graafe_tests.py, toolkit/examples/m100.py (code/aq4_graafe.sh)", TABLES, True),
    (r"graafe/random_nodes", "code/aq7_graafe_random.py", TABLES, True),
    (r"graafe/released_files", "code/aq6_released_files.py", "the authors' repository", False),
    (r"graafe/", "code/aq1_graafe.py, aq2_graafe_eval.py, aq5_graafe_views.py", RAW, False),
    (r"printed/", "code/aj3_printed.py runs the script named in the first line of the file", RAW, False),
    (r"power/p4_summary", "code/p4_power_precursor.py", RAW, False),
    (r"clock/c", "code/c1_clock_error.py, c3_watchdog.py", RAW, False),
    (r"clock/(f1|r3)", "code/f1_curve_data.py, r3_clock_table.py", RAW, False),
    (r"clock/s3", "code/s3_funnel.py", RAW, False),
    (r"clock/typical", "code/ar1_typical_failure.py", RAW, False),
    (r"clock/silences", "code/ai1_alive.py", RAW, False),
    (r"ceiling/", "code/e3_ceiling.py to e8_helios.py", RAW, False),
    (r"effective/", "code/w1_effective_lead.py", RAW, False),
    (r"m100_full/b5|m100_full/b11", "code/b5_signal.py, b10_train.py, b11_eval.py", RAW, False),
    (r"views/heartbeat", "code/ad3_heartbeat_only.py", RAW, False),
    (r"views/", "code/s8b_node_vs_job.py, s8c_dead_hits.py", RAW, False),
    (r"learned/nolimit/", "code/ac1_nolimit.py, ad2_nolimit_eval.py", RAW, False),
    (r"learned/final", "code/ad1_models_final.py", RAW, False),
    (r"learned/n", "code/n1_who_when.py to n7_curve.py", RAW, False),
    (r"learned/o", "code/o4_alcf.py, o5_scaled.py", RAW, False),
    (r"learned/", "code/l0_inputs.py to l2_eval.py", RAW, False),
    (r"stampede/(S_|j)", "code/j0_fresco.py to j2_deconv.py", RAW, False),
    (r"stampede/k", "code/k1_stampede.py", RAW, False),
    (r"stampede/m", "code/m0_features.py to m2_select.py", RAW, False),
    (r"stampede/n", "code/n1_who_when.py, n3_shuffle.py", RAW, False),
    (r"stampede/o5", "code/o5_scaled.py", RAW, False),
    (r"stampede/o", "code/o1_risk_intervals.py, o2_why.py", RAW, False),
    (r"whenonly/", "code/z1_when_rows.py to z10_placebo_scores.py", RAW, False),
    (r"rawsys/", "code/aa1_os_readings.py to aa3_os_rules.py", RAW, False),
    (r"mira/", "code/h3_mira_task.py, m7_crossover.py, m9_select.py", RAW, False),
    (r"theta/", "code/t5_signal.py to t7_dead.py", RAW, False),
    (r"seren/", "code/a3_seren_clock.py", RAW, False),
    (r"cray/", "code/h0_cray_extract.py, h1_cray_clock.py", RAW, False),
    (r"(nd_shape|placebo_shape)", "code/exp9h_shape.py", RAW, False),
    (r"sc_shape", "code/sc_replicate.py", RAW, False),
    (r"superseded/", "earlier version, quoted as such in the paper", "see results/superseded", False),
]


def files_read(script, *args):
    """paths below results/ that a script of the paper opens"""
    used, active = set(), [True]

    def hook(event, a):
        if active[0] and event == "open" and isinstance(a[0], (str, bytes)):
            p = Path(os.path.realpath(os.fsdecode(a[0])))
            if (ROOT / "results").resolve() in p.parents and p.is_file():
                used.add(p.relative_to((ROOT / "results").resolve()).as_posix())

    sys.addaudithook(hook)
    old, sys.argv = sys.argv, [script, *args]
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            runpy.run_path(str(ROOT / "paper" / script), run_name="__main__")
        except SystemExit:
            pass
    sys.argv = old
    active[0] = False
    return used


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package():
    for path in sorted(ROOT.rglob("*")):
        name = path.relative_to(ROOT).as_posix()
        if path.is_file() and not any(s in name for s in SKIP):
            yield name, path


if sys.argv[1:] == ["verify"]:
    stored = dict(reversed(line.split("  ", 1)) for line in (ROOT / "MANIFEST.sha256").read_text().splitlines())
    now = {name: digest(path) for name, path in package()}
    changed = sorted(k for k in stored if now.get(k) not in (None, stored[k]))
    print(f"{len(stored)} files in the manifest; changed: {changed or 'none'}; missing: {sorted(set(stored) - set(now)) or 'none'}; new: {sorted(set(now) - set(stored)) or 'none'}")
    sys.exit(bool(changed or set(stored) - set(now)))

if (ROOT / "paper" / "check_numbers.py").exists():
    import tempfile

    used = files_read("check_numbers.py") | files_read("make_tables.py", str(ROOT / "results"), tempfile.mkdtemp())
    rows = []
    for name in sorted(used):
        rule = next((r for r in RULES if re.match(r[0], name)), None)
        if rule is None:
            print("no rule for", name)
            continue
        rows.append(dict(file="results/" + name, script=rule[1], needs=rule[2], reproduced_from_tables="yes" if rule[3] else "no", sha256=digest(ROOT / "results" / name)))
    rows = pd.DataFrame(rows)
    rows.to_csv(ROOT / "results" / "SOURCES.csv", index=False)
    print(rows.groupby(["reproduced_from_tables", "needs"]).size().to_string())
lines = [f"{digest(path)}  {name}" for name, path in package()]
(ROOT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
print(len(lines), "files in the manifest")
