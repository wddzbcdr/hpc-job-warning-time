#!/bin/bash
# usage: a0_get.sh OUTDIR COOKIEJAR NAME...   download ALCF public files (gzip) with the session opened by the registration form; skips complete files
out=$1; J=$2; shift 2; mkdir -p "$out"; cd "$out" || exit 1
for n in "$@"; do
  [ -s "$n.csv.gz" ] && gzip -t "$n.csv.gz" 2>/dev/null && { echo "have $n"; continue; }
  c=$(curl -sS --retry 4 -b "$J" -o "$n.csv.gz" -w "%{http_code} %{size_download} %{time_total}s" "https://reports.alcf.anl.gov/data/data/$n.csv.gz"); echo "$n $c"
done
