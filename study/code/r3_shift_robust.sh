#!/bin/bash
# the selection with the final tests under wrong loss times (0 to 30 minutes late) and under other settings; results in shift2/ and robust2/
cd /tmp/work; export OMP_NUM_THREADS=1
cat > robust2/list.txt <<'L'
{"name":"base"}
{"name":"unit","credit":"unit"}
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
{"name":"phi10","share":0.1,"hours":"best"}
{"name":"phi100","share":1.0,"hours":"best"}
{"name":"never","hours":1e9}
{"name":"half","hours":"half"}
{"name":"double","hours":"double"}
{"name":"Sminus5","shift_S":-5}
{"name":"Splus5","shift_S":5}
{"name":"Splus15","shift_S":15}
L
python3 - <<'P'
import json
best={'mira':{.1:6,.3:8,1.:16},'theta':{.1:6,.3:12,1.:48},'stampede':{.1:1.5,.3:3,1.:6},'m100':{.1:6,.3:8,1.:16}}      # best single interval on the first 60% for each checkpoint size (jobclock.best_interval; Theta at 0.3 fixed in addendum Q)
out=[]
for l in open('/tmp/work/robust2/list.txt'):
    j=json.loads(l)
    for s in best:
        k=dict(j); h=k.get('hours'); 
        if h=='best': k['hours']=best[s][k['share']]
        elif h=='half': k['hours']=best[s][.3]/2
        elif h=='double': k['hours']=best[s][.3]*2
        out.append((s,json.dumps(k),'robust2'))
for x in (0,3,6,9,12,14,15,16,18,21,24,27,30):
    for s in ('mira','theta'): out.append((s,json.dumps(dict(name=f'S{x}',shift_S=x)),'shift2'))
open('/tmp/work/robust2/jobs.txt','w').write('\n'.join('\t'.join(o) for o in out)+'\n')
P
run(){ s=$1; j=$2; o=$3; n=$(python3 -c "import json,sys; print(json.loads(sys.argv[1])['name'])" "$j"); case $s in m100) python3 -I /tmp/tk/examples/m100.py tables $o seed0 0 "$j";; stampede) python3 -I /tmp/tk/examples/stampede.py tables $o "$j";; *) python3 -I /tmp/tk/examples/alcf.py $s tables $o "$j";; esac > $o/${s}_$n.log 2>&1; }
export -f run
while IFS=$'\t' read -r s j o; do printf '%s\0%s\0%s\0' "$s" "$j" "$o"; done < robust2/jobs.txt | xargs -0 -n 3 -P ${1:-2} bash -c 'run "$1" "$2" "$3"' _
echo done
