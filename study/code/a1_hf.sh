#!/bin/bash
# usage: a1_hf.sh OUTDIR FILE...   public AcmeTrace files (CC BY 4.0) from Hugging Face
out=$1; shift; mkdir -p "$out"
for f in "$@"; do o="$out/$(basename $f)"; curl -sSL --retry 5 -C - -o "$o" -w "$f %{http_code} %{size_download} %{time_total}s\n" "https://huggingface.co/datasets/Qinghao/AcmeTrace/resolve/main/$f"; done
