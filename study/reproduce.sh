#!/bin/bash
# Computes again, from the reduced tables in data/tables, every result of the paper that needs no raw data, and compares it
# with results/ and paper/tables/. Nothing in the package is changed; all output goes to the folder OUT.
#
#   bash reproduce.sh OUT [PROCESSES]        45 to 60 minutes with 3 processes and 8 GB of memory
#
# Results that need the raw records or large intermediate files (training of the models, random units, the clocks of the
# single systems) are listed in results/SOURCES.csv with the script that made them.
set -u
ROOT=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?usage: reproduce.sh OUT [PROCESSES]}
N=${2:-3}
T=$ROOT/data/tables
C=$ROOT/code
mkdir -p "$OUT" && OUT=$(cd "$OUT" && pwd)
mkdir -p "$OUT"/{log,new/final4,new/audit,new/net,new/selection,new/value,new/timeshift,new/anyunit,new/robust,new/shift,new/netop,new/control,new/checks,tables}
export OMP_NUM_THREADS=1 PAPER2_TABLES=$T PAPER2_OUT=$OUT/new
step() { # name, command ...
    local name=$1 start=$SECONDS; shift
    "$@" > "$OUT/log/$name.log" 2>&1
    local code=$?
    printf '%-28s exit code %d, %d s\n' "$name" $code $((SECONDS - start))
}

echo "1. tests of the library"
step toolkit_tests python3 -m pytest -q "$ROOT/toolkit/tests"
tail -1 "$OUT/log/toolkit_tests.log"

echo "2. choices of all standards on the five systems, main endpoint and wider lists of lost jobs"
step final bash "$C/af2_final.sh" "$T" "$OUT/new/final4" "$N"
step graafe bash "$C/aq4_graafe.sh" "$T" "$OUT/new/graafe"
step graafe_random python3 -I "$C/aq7_graafe_random.py" "$T" "$OUT/new/graafe/choice/m100_choice_seed0_graafe_machine_alone.csv" "$OUT/new/graafe/random_nodes.csv"

echo "3. second programs, written from the text of the paper"
step second_program python3 -I "$ROOT/verify/second_implementation.py" "$T" "$OUT/new/final4" mira theta intrepid stampede m100 m100_lost_node m100_any_node
step second_program_graafe python3 -I "$ROOT/verify/second_implementation.py" "$T" "$OUT/new/graafe/choice" m100_graafe
grep -h "numbers equal" "$OUT/log/second_program.log" "$OUT/log/second_program_graafe.log"
step second_events python3 -I "$ROOT/verify/second_events.py" "$T" "$OUT/new/final4" "$OUT/new/checks/second_events.csv"
step second_leads_costs python3 -I "$ROOT/verify/second_leads_costs.py" "$ROOT/results" "$T" "$OUT/new/checks/second_leads_costs.csv"
step second_stampede_delay python3 -I "$ROOT/verify/second_stampede_delay.py" "$ROOT/results" "$OUT/new/checks/second_stampede_delay.csv"
step bounds python3 -I "$ROOT/verify/bounds.py"
cat "$OUT/log/bounds.log"

echo "4. checkpoint intervals, policies, months of records"
step intervals python3 "$C/ab2_intervals.py" "$T" "$OUT/new/audit"
for share in 0.1 0.3 1; do for scheme in partner shared local; do step "policies_${share}_$scheme" python3 "$C/v6_policies.py" $share $scheme; done; done
step breakeven python3 "$C/v8_breakeven.py"
step interval_saving python3 -I "$C/v9_interval_saving.py" "$OUT/new/value/interval_saving.csv"
step breakeven_interval python3 -I "$C/v10_breakeven_interval.py" "$OUT/new/value/breakeven_interval.csv"
step months env PROCESSES="$N" python3 "$C/v7_months.py"
step months_no_schedule env PROCESSES="$N" python3 "$C/v7_months.py" 0
step second_months python3 -I "$ROOT/verify/second_months.py" "$T" "$OUT/new/checks/second_months.csv"
step intervals_all python3 "$C/ag2_intervals_all.py" "$OUT/new/audit/intervals_all_node_fail.csv"
step small_numbers python3 "$C/ac5_checks.py" "$ROOT/results/ledger" "$ROOT/results/views" "$ROOT/results/views/s8b_node_vs_job.csv" "$OUT/new/audit"

echo "5. later savings with resampled weeks, distinct incidents, warnings moved in time, outages"
for s in m100 mira theta intrepid stampede; do step "net_$s" python3 "$C/ac3_net_bootstrap.py" $s "$T" "$OUT/new/final4" "$OUT/new/net"; done
step distinct python3 "$C/ac6_distinct.py" "$T" "$OUT/new/final4" "$OUT/new/selection/distinct.csv"
step by_budget python3 "$C/ac4_table7.py" "$OUT/new/final4" "$OUT/new/net" "$ROOT/results/replay" "$OUT/new/selection/by_budget.csv"
step shift_m100 python3 "$C/ao2_shift_m100.py" "$T" "$OUT/new/anyunit"
step second_shift python3 -I "$ROOT/verify/second_shift.py" "$T" "$OUT/new/final4" "$OUT/new/checks/second_shift.csv"
echo "   side by side: warnings moved in time (15 minutes); second programs for the positive control (15 minutes) and for rules on random units"
step time_shift env PROCESSES=1 python3 "$C/ag1_time_shift.py" "$T" "$OUT/new/final4" "$OUT/new/timeshift" &
step second_control python3 -I "$ROOT/verify/second_control.py" "$T" "$ROOT/results" "$OUT/new/checks/second_control.csv" &
step second_replays python3 -I "$ROOT/verify/second_replays.py" "$T" "$ROOT/results" "$OUT/new/checks/second_replays.csv" &
wait
step outages python3 "$C/ag3_outages.py" "$T" "$OUT/new/final4" "$OUT/new/timeshift"
step before_outages python3 "$C/ag5_before_outages.py" "$T" "$OUT/new/timeshift/before_outages.csv"
step total_change python3 "$C/ag4_total_change.py" "$T" "$ROOT/results/replay" "$OUT/new/anyunit/p2_m100_total_change.csv"
step point_estimates python3 "$C/u1_net.py"
step saving_jobs python3 "$C/aj4_saving_jobs.py"
step history_rank python3 "$C/x5_history_rank.py"
step second_history python3 -I "$ROOT/verify/second_history.py" "$T" "$OUT/new/netop/x5_history.csv" "$OUT/new/checks/second_history.csv"

echo "6. positive control on Marconi100"
mkdir -p "$OUT/control"
for k in 0 1 2; do echo "python3 -I '$ROOT/toolkit/examples/m100.py' '$T' '$OUT/control' seed$k 50 '{\"scheme\":\"partner\",\"name\":\"partner\"}' > '$OUT/log/control_seed$k.log' 2>&1"; done | xargs -d '\n' -P "$N" -I{} bash -c '{}'
for k in 0 1 2; do cp "$OUT/control/m100_control_seed${k}_partner.csv" "$OUT/new/control/m100_partner_seed$k.csv"; done
# the same with the false warnings of a real model (plan AI)
for m in A B C; do for k in 0 1 2; do echo "python3 -I '$ROOT/toolkit/examples/m100.py' '$T' '$OUT/control' seed$k 10 '{\"scheme\":\"partner\",\"name\":\"false$m\",\"false\":\"$m\"}' > '$OUT/log/control_false${m}_seed$k.log' 2>&1"; done; done | xargs -d '\n' -P "$N" -I{} bash -c '{}'
for m in A B C; do for k in 0 1 2; do cp "$OUT/control/m100_control_seed${k}_false$m.csv" "$OUT/new/control/m100_false${m}_seed$k.csv"; done; done
step second_mixed_control python3 -I "$ROOT/verify/second_mixed_control.py" "$T" "$ROOT/results" "$OUT/new/checks/second_mixed_control.csv" 3 "$N"

echo "7. other settings, wrong loss times, losses dated with weaker evidence"
step robust_settings python3 "$C/r3_robust.py" settings "$T" "$OUT/new/robust" "$N" "$ROOT/data/tables_mira_task"
step second_variants python3 -I "$ROOT/verify/second_variants.py" "$T" "$OUT/new/robust" "$OUT/new/checks/second_variants.csv" "$N" "$ROOT/data/tables_mira_task"
tail -1 "$OUT/log/second_variants.log"
step robust_shift python3 "$C/r3_robust.py" shift "$T" "$OUT/new/shift" "$N"
step second_clock_error python3 -I "$ROOT/verify/second_clock_error.py" "$T" "$OUT/new/shift" "$OUT/new/checks/second_clock_error.csv"
tail -1 "$OUT/log/second_clock_error.log"
step robust_summary python3 "$C/r4_robust_table.py" "$OUT/new/robust" "$OUT/new/shift"
step loss_dates env PROCESSES="$N" python3 "$C/ah2_loss_dates.py" "$T" "$OUT/new/checks"
step event_window python3 -I "$C/am1_event_window.py" "$T" "$OUT/new/final4" "$OUT/new/checks/event_window.csv"
[ -f "$ROOT/RESEARCH_LOG.md" ] && step plan_hashes python3 -I "$C/aj1_plan_hashes.py" "$OUT/new/checks/plan_hashes.csv"      # the log is not in the public copy

echo "8. tables, figures and numbers of the paper"
step tables python3 "$ROOT/paper/make_tables.py" "$ROOT/results" "$OUT/tables"
step figures python3 -I "$ROOT/paper/figures.py" "$ROOT/results" "$OUT/figures" "$T"
if [ -f "$ROOT/paper/check_numbers.py" ]; then           # needs the text of the paper, which is not in the public copy
    step numbers bash -c "cd '$ROOT/paper' && python3 -I check_numbers.py"
    tail -1 "$OUT/log/numbers.log"
fi

echo "9. comparison with the stored results"
mv "$OUT/new/value" "$OUT/new/policies"
python3 "$C/compare_results.py" "$OUT/new" "$ROOT/results" | tee "$OUT/log/comparison.log"
python3 "$C/compare_results.py" "$OUT/tables" "$ROOT/paper/tables" | tee "$OUT/log/comparison_tables.log"
