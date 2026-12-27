#!/bin/bash
# Robustness: rerun the three systems with other windows, incident gaps, notification rules, checkpoint sizes and loss-time errors
cd /tmp/work; mkdir -p robust; export OMP_NUM_THREADS=1
cat > robust/list.txt <<'L'
{"name":"base"}
{"name":"late5","late":5}
{"name":"late30","late":30}
{"name":"early60","early":60}
{"name":"early180","early":180}
{"name":"early1440","early":1440}
{"name":"gap10","incident_gap":10}
{"name":"gap60","incident_gap":60}
{"name":"gap180","incident_gap":180}
{"name":"merge30","merge":30}
{"name":"merge120","merge":120}
{"name":"phi10","share":0.1}
{"name":"phi100","share":1.0}
{"name":"Sminus5","shift_S":-5}
{"name":"Splus5","shift_S":5}
{"name":"Splus15","shift_S":15}
L
while read -r j; do echo "$j"; done < robust/list.txt | xargs -d '\n' -P 3 -I{} bash -c 'n=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])[\"name\"])" "$1"); python3 -I toolkit/examples/alcf.py mira /tmp/work robust 0 "$1" > robust/mira_$n.log 2>&1; python3 -I toolkit/examples/alcf.py theta /tmp/work robust 0 "$1" > robust/theta_$n.log 2>&1; python3 -I toolkit/examples/m100.py /tmp/work robust seed0 0 0 "$1" > robust/m100_$n.log 2>&1' _ {}
