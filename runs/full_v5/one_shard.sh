#!/bin/bash
# One decoder shard: one_shard.sh <shards> <model> <shard> <hints dir>. Called by run_all.sh.
shards=$1 m=$2 s=$3 hints=$4
python scripts/eval/hint_arms_eval.py decoder --out runs/full_v5/$m --hints "$hints" \
    --labels ../data/freeset/retest_labels_v5 --attempts 16 --shards "$shards" --shard "$s" \
    > runs/full_v5/$m/logs/decoder_$s.log 2>&1 || echo "[full_v5] $m shard $s FAILED"
