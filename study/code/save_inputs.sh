#!/bin/bash
# copy the small tables that every result can be recomputed from into the project folder (the container is temporary)
D=/mnt/project-files/paper2/data
cd /tmp/work
for f in x1_*.parquet x2_*.parquet x2_*_meta.json x3_*.parquet s3_base.parquet; do [ -e "$f" ] && cp -u "$f" $D/inputs/; done
mkdir -p $D/inputs/anyunit $D/inputs/stampede $D/inputs/learn
cp -u anyunit/*_alerts.parquet anyunit/*_losses.parquet anyunit/*_jobs.parquet $D/inputs/anyunit/
cp -u fresco/k_losses.parquet fresco/m2_alerts.pkl $D/inputs/stampede/
for f in learn/*scores.npz learn/*in.npz; do s=$(stat -c %s "$f"); [ $s -lt 300000000 ] && cp -u "$f" $D/inputs/learn/; done
cd /tmp/alcf/red; for f in interrupted jobs theta_jobs theta_node theta_fail theta_nodejobs theta_rules rules fatal tasks; do cp -u $f.parquet $D/alcf_reduced/; done
for f in ANL-*.parquet; do cp -u "$f" $D/alcf_reduced/; done
echo done > $D/.saved
