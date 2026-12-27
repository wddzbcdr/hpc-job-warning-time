#!/bin/bash
# Mira from the raw event log to the tables in data/tables, in the order in which the steps depend on each other (addenda AC and AD).
# Reads /tmp/alcf/mira (public files of the Argonne Leadership Computing Facility), keeps intermediate files in /tmp/alcf/red and /tmp/work.
# usage: ak1_mira_chain.sh LOG_DIR
C=$(cd "$(dirname "$0")" && pwd); LOG=$1; mkdir -p "$LOG"; export OMP_NUM_THREADS=3
step() { local n=$1 s=$SECONDS; shift; "$@" > "$LOG/$n.log" 2>&1; echo "$n exit code $? $((SECONDS - s)) s"; }
[ -n "$REDUCE" ] && ls -S /tmp/alcf/mira/ANL-ALCF-RE-MIRA_*.csv.gz | xargs -P 3 -I{} python3 "$C/m1_ras_reduce.py" {} > "$LOG/m1.log" 2>&1
step m3_tasks python3 "$C/m3_tasks.py"
step m4_link python3 "$C/m4_link.py" 2013                                 # all years at once need more than 12 GB
step m5_interrupt python3 "$C/m5_interrupt.py"
step m6_warn python3 "$C/m6_warn.py"
step m7_crossover python3 "$C/m7_crossover.py"
step m9_select python3 "$C/m9_select.py"
step al1_partitions python3 "$C/al1_mira_partitions.py" "$C/../results/checks/mira_partitions.csv"          # the midplanes of every partition (addendum AD)
step x2_export python3 "$C/x2_export_alcf.py" mira
step p0_jobs python3 "$C/p0_alcf_jobs.py" mira
