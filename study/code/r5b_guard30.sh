#!/bin/bash
cd /tmp/work; export OMP_NUM_THREADS=1
for x in 0 3 6 9 12 14 15 16 18 21 24 27 30; do for s in mira theta; do echo "$s $x"; done; done | xargs -n 2 -P 2 bash -c 'python3 -I /tmp/tk2/examples/alcf.py $0 tables shift2 "{\"name\":\"G30_S$1\",\"shift_S\":$1,\"guard\":30}" > shift2/${0}_G30_S$1.log 2>&1'
echo done > shift2/.guard30
