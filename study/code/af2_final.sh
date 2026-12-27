#!/bin/bash
# The frozen choices (addenda Y, Z and AF): recoverable checkpoints, intervals from past data, one endpoint for choice and result.
# Marconi100: three training runs, three ways to store a checkpoint; the wider lists of lost jobs only as a check. usage: af2_final.sh TABLES OUT [PROCESSES]
D=$1; O=$2; N=${3:-3}; X=$(cd "$(dirname "$0")/../toolkit/examples" && pwd); mkdir -p $O; export OMP_NUM_THREADS=1
( for s in mira theta intrepid; do echo "python3 -I $X/alcf.py $s $D $O > $O/$s.log 2>&1"; done
echo "python3 -I $X/stampede.py $D $O > $O/stampede.log 2>&1"
for t in seed0 seed1 seed2; do
  for c in partner shared local; do echo "python3 -I $X/m100.py $D $O $t 0 '{\"scheme\":\"$c\",\"name\":\"$c\"}' > $O/m100_${t}_$c.log 2>&1"; done
  echo "python3 -I $X/m100.py $D $O $t 0 '{\"endpoint\":\"any node\",\"name\":\"any_node\"}' > $O/m100_${t}_any_node.log 2>&1"
  echo "python3 -I $X/m100.py $D $O $t 0 '{\"endpoint\":\"lost node\",\"name\":\"lost_node\"}' > $O/m100_${t}_lost_node.log 2>&1"
  echo "python3 -I $X/m100.py $D $O $t 0 '{\"endpoint\":\"lost node, not completed\",\"name\":\"lost_node_not_completed\"}' > $O/m100_${t}_lost_node_not_completed.log 2>&1"
done ) | xargs -d '\n' -P $N -I{} bash -c '{} || echo failed'
echo finished
