#!/bin/bash
# replay stages 1 to 3 of the public repository, main window, seed 0 (scripts unchanged)
cd /tmp/replay || exit 1
R=$(ls work/all/*.tar | xargs -n1 basename | sed 's/.tar//' | grep -v other)
date -u +%T; echo $R | tr ' ' '\n' | xargs -P 4 -n 6 python3 scripts/replay1.py >> work/rep/s1.log 2>&1; ls work/rep/s1 | wc -l; date -u +%T
python3 scripts/replay2.py main; date -u +%T
