#!/bin/bash
# usage: e1_fetch.sh   public job tables of CC-IN2P3 (Zenodo 18668107); skips complete files
cd /tmp/dl/in2p3; for m in 01 02 03 04 05 06 07 08 09 10 11 12; do echo $m; done | xargs -P 4 -I{} sh -c '[ -s {}.tgz ] && gzip -t {}.tgz 2>/dev/null || curl -sS --retry 5 -L -o {}.tgz "https://zenodo.org/api/records/18668107/files/{}.tsv.tar.gz/content" -w "{} %{http_code} %{size_download} %{time_total}s\n"'
