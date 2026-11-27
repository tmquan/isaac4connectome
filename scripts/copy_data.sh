#!/usr/bin/env bash
# Run on the Mac. Streams the small SNEMI3D + CREMI sample files (~0.9 GB) from the data host
# to the render host through this machine (the two servers cannot SSH to each other).
# Destination on render host: ~/data/EM/{SNEMI3D,CREMI3D}. Source files are only read.
set -eu
SRC=fractal-ts2-099; DST=pmgb300ws-0236
FILES="SNEMI3D/AC3_em_inputs.h5 SNEMI3D/AC3_labels.h5 SNEMI3D/AC4_em_inputs.h5 SNEMI3D/AC4_labels.h5
SNEMI3D/train_em_inputs.h5 SNEMI3D/train_labels.h5 SNEMI3D/test_em_inputs.h5
SNEMI3D/AC3_em_inputs.h5.norm.json SNEMI3D/AC4_em_inputs.h5.norm.json
SNEMI3D/train_em_inputs.h5.norm.json SNEMI3D/test_em_inputs.h5.norm.json
CREMI3D/sample_A_20160501.hdf CREMI3D/sample_B_20160501.hdf CREMI3D/sample_C_20160501.hdf
CREMI3D/cremi3d_sample_A_volume.h5.norm.json CREMI3D/cremi3d_sample_B_volume.h5.norm.json
CREMI3D/cremi3d_sample_C_volume.h5.norm.json"
echo ">> streaming $(echo $FILES | wc -w | tr -d ' ') files $SRC -> $DST:~/data/EM"
ssh "$SRC" "cd /scratch/EM && tar cf - $(echo $FILES)" \
  | ssh "$DST" 'mkdir -p ~/data/EM && tar xf - -C ~/data/EM'
ssh "$DST" 'cd ~/data/EM && du -sh . && ls -la SNEMI3D CREMI3D'
