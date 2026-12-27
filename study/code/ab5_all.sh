#!/bin/bash
# All random replays (addendum Y4). usage: ab5_all.sh OCC_DIR OUT_DIR
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1; C=/mnt/project-files/paper2/code/ab5_replay.py
for m in free rack; do for f in intrepid mira theta mira_models theta_models m100_seed0 m100_seed1 m100_seed2 stampede; do echo "$f $m"; done; done | xargs -P 3 -L 1 bash -c 'n=1000; [ $0 = stampede ] && n=200; python3 '$C' $0 '$1' '$2' $n $1 > '$2'/log_$0_$1 2>&1'
echo finished
