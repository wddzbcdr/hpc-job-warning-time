#!/bin/bash
# Addendum AH: what the four standards choose when GRAAFE competes, from the reduced tables (marconi100_alerts_graafe, marconi100_alert_jobs_graafe).
# Needs no raw data; the tables themselves come from aq1_graafe.py (scores) and aq2_graafe_eval.py (thresholds and warnings).
# usage: aq4_graafe.sh TABLES OUT_DIR
set -e
P=$(cd "$(dirname "$0")/.." && pwd); T=$1; O=$2; mkdir -p "$O/choice"
run() { python3 -I "$P/toolkit/examples/m100.py" "$T" "$O/choice" "$1" 0 "{\"with\":\"graafe\",\"models\":\"$2\",\"name\":\"graafe_$3\"}" | tail -5; }
for x in machine:G rack:H; do                        # one scale for the machine (plan), one scale for each rack (note in the addendum)
    run seed0 "${x#*:}" "${x%:*}_alone"              # GRAAFE alone: the seed of our predictors plays no part
    for s in 0 1 2; do run seed$s "ABC${x#*:}" "${x%:*}_with"; done
done
python3 -I "$P/code/aq3_graafe_tests.py" "$T" "$O/choice" "$O"
