#!/bin/bash
# The scripted search (16 attempts, fast simulator; called the decoder before 11-20) on every (netlist, fault) problem of the held-out
# v5 validation split: 34,266 problems on 295 netlists (user request 11-20). Rows from
#   hint_arms_eval.py rows --dataset ../data/freeset/v5_rows --all-problems --out runs/full_v5/rows
# Each model reuses the hints its own eval chain wrote for all validation problems.
#   bash runs/full_v5/run_all.sh            # all models, 8 shards each, 24 processes at a time
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
umask 0002
export PYTHONPATH=$PWD DATA_PREPROCESSING_ROOT=/proj/trela/christos/transformers_atpg/data_preprocessing_seq-v5
export FAULT_SIM_BACKEND=fast OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
M=/proj/trela/christos/transformers_atpg
F=runs/full_v5
SHARDS=${SHARDS:-8}
declare -A H=(
  [R3S]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/R3S/hints [G]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G/hints
  [A]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/A/hints [A2]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/A2/hints
  [G12]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G12/hints [G18]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G18/hints
  [S]=$M/libatpgllm_size-arm/runs/sweep_encoder/S/hints
  [GAB]=$M/libatpgllm_stage-ab/runs/stage_ab/GAB/stage_b/hints [AAB]=$M/libatpgllm_stage-ab/runs/stage_ab/AAB/stage_b/hints
  [A2AB]=$M/libatpgllm_stage-ab/runs/stage_ab/A2AB/stage_b/hints [SAB]=$M/libatpgllm_stage-ab/runs/stage_ab/SAB/stage_b/hints
  [G30K]=$M/libatpgllm_stage-ab/runs/stage_ab/G30K/stage_b/hints
  [SW256]=$PWD/runs/size_wiring/SW256/eval/hints [SW128]=$PWD/runs/size_wiring/SW128/eval/hints
  [SW64]=$PWD/runs/size_wiring/SW64/eval/hints [SW32]=$PWD/runs/size_wiring/SW32/eval/hints
  [SW256_at128]=$PWD/runs/size_wiring/SW256_at128/eval/hints [SW256_at64]=$PWD/runs/size_wiring/SW256_at64/eval/hints
  [SW256_at32]=$PWD/runs/size_wiring/SW256_at32/eval/hints)
MODELS=${MODELS:-"A SW256 S R3S G A2 SW128 SW64 SW32 SW256_at128 SW256_at64 SW256_at32 GAB AAB A2AB SAB G30K G12 G18"}
echo "[full_v5] start $(date -Is) $(hostname) commit=$(git rev-parse --short HEAD) rows=$(wc -l < $F/rows/rows.jsonl)"
jobs=$F/jobs.txt; : > $jobs
for m in $MODELS; do
    [ -d "${H[$m]}" ] || { echo "[full_v5] no hints for $m"; exit 1; }
    mkdir -p $F/$m/logs
    ln -sf $PWD/$F/rows/rows.jsonl $F/$m/rows.jsonl
    for s in $(seq 0 $((SHARDS - 1))); do echo "$m $s ${H[$m]}" >> $jobs; done
done
xargs -P ${PARALLEL:-24} -L 1 bash $F/one_shard.sh $SHARDS < $jobs
echo "[full_v5] searches done $(date -Is)"
for m in $MODELS; do echo "$m $(cat $F/$m/{decoder,search}.s*.jsonl | wc -l) rows, $(grep -c '"rejected": true' $F/$m/{decoder,search}.s*.jsonl | awk -F: '{s+=$2} END {print s}') rejected"; done
chgrp -R trela $F 2>/dev/null
