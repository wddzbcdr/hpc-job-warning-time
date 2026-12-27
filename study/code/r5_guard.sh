#!/bin/bash
# the same wrong loss times with a bill that credits only checkpoints finished at least 15 minutes before the recorded loss
cd /tmp/work; export OMP_NUM_THREADS=1
for x in 0 3 6 9 12 14 15 16 18 21 24 27 30; do for s in mira theta; do echo "$s $x"; done; done | xargs -n 2 -P 2 bash -c 'python3 -I /tmp/tk2/examples/alcf.py $0 tables shift2 "{\"name\":\"G15_S$1\",\"shift_S\":$1,\"guard\":15}" > shift2/${0}_G15_S$1.log 2>&1'
python3 -I /tmp/tk2/examples/stampede.py tables robust2 '{"name":"guard15","guard":15}' > robust2/stampede_guard15.log 2>&1
for s in mira theta; do python3 -I /tmp/tk2/examples/alcf.py $s tables robust2 '{"name":"guard15","guard":15}' > robust2/${s}_guard15.log 2>&1; done
python3 -I /tmp/tk2/examples/m100.py tables robust2 seed0 0 '{"name":"guard15","guard":15}' > robust2/m100_guard15.log 2>&1
echo done > shift2/.guard
