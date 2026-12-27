#!/bin/bash
# Final choices with recoverable checkpoints, intervals from past data and one endpoint for choice and result (addendum Y1, Y2, Y5). usage: ab3_final.sh TABLES OUT
D=$1; O=$2; X=/tmp/tk4/examples; mkdir -p $O; export OMP_NUM_THREADS=1
( for s in mira theta intrepid; do echo "python3 -I $X/alcf.py $s $D $O > $O/$s.log 2>&1"; done
echo "python3 -I $X/stampede.py $D $O > $O/stampede.log 2>&1"
for t in seed0 seed1 seed2; do for c in partner shared local; do for e in "lost node" NODE_FAIL; do n=${c}_${e// /_}; echo "python3 -I $X/m100.py $D $O $t 0 '{\"scheme\":\"$c\",\"endpoint\":\"$e\",\"name\":\"$n\"}' > $O/m100_${t}_$n.log 2>&1"; done; done; done ) | xargs -d '\n' -P 3 -I{} bash -c '{}'
echo finished
