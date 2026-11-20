#!/bin/bash
# ITC'99 test set (user go 2026-11-19): one graph model's hints and the scripted decoder
# with 16 attempts on every evaluation row, fast simulator, on CPU. Same chain as the
# 603-row v5 evaluation, without reach by hops.
#
#   MODEL=A bash runs/itc99_eval/run_model.sh              # checkpoint from the table below
#   MODEL=SW256_at64 CKPT=... CAP=64 bash runs/itc99_eval/run_model.sh
set -euo pipefail
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
umask 0002
M=/proj/trela/christos/transformers_atpg
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 FAULT_SIM_BACKEND=fast
export DATA_PREPROCESSING_ROOT=$M/data_preprocessing_seq-v5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
DATA=${DATA:-$M/data/itc99/build/all}
LABELS=$DATA/labels
MODEL=${MODEL:?set MODEL}
declare -A CK=(
  [R3S]=$M/libatpgllm_sweep-encoder/runs/ref/r3s/best.pt
  [G]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G/best.pt
  [A]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/A/best.pt
  [A2]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/A2/best.pt
  [G12]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G12/best.pt
  [G18]=$M/libatpgllm_sweep-encoder/runs/sweep_encoder/G18/best.pt
  [S]=$M/libatpgllm_size-arm/runs/sweep_encoder/S/best.pt
  [GAB]=$M/libatpgllm_stage-ab/runs/stage_ab/GAB/stage_b/best.pt
  [AAB]=$M/libatpgllm_stage-ab/runs/stage_ab/AAB/stage_b/best.pt
  [A2AB]=$M/libatpgllm_stage-ab/runs/stage_ab/A2AB/stage_b/best.pt
  [SAB]=$M/libatpgllm_stage-ab/runs/stage_ab/SAB/stage_b/best.pt
  [G30K]=$M/libatpgllm_stage-ab/runs/stage_ab/G30K/stage_b/best.pt
  [SW256]=$PWD/runs/size_wiring/SW256/train/best.pt
  [SW128]=$PWD/runs/size_wiring/SW128/train/best.pt
  [SW64]=$PWD/runs/size_wiring/SW64/train/best.pt
  [SW32]=$PWD/runs/size_wiring/SW32/train/best.pt
)
CKPT=${CKPT:-${CK[$MODEL]:-}}
[ -s "$CKPT" ] || { echo "[itc99-eval] no checkpoint for $MODEL"; exit 1; }
capflag=(); [ -n "${CAP:-}" ] && capflag=(--view-cap "$CAP")
E=runs/itc99_eval/$MODEL
mkdir -p "$E/hints/logs"
[ -s "$E/rows.jsonl" ] || cp "$DATA/eval/rows.jsonl" "$E/"
echo "[itc99-eval] $MODEL $(hostname) ckpt=$CKPT cap=${CAP:-model} commit=$(git rev-parse --short HEAD) start=$(date -Is)"
shards=${SHARDS:-12}; pids=()
for s in $(seq 0 $((shards - 1))); do
    PYG_HOME="/var/tmp/pyg_itc99_${MODEL}_$s" nice -n 5 python -m atpgllm.graph.scripts.retest_hints \
        --checkpoint "$CKPT" --labels "$LABELS" --split validation --out "$E/hints" --shards "$shards" \
        --shard "$s" --device cpu "${capflag[@]}" > "$E/hints/logs/validation_$s.log" 2>&1 &
    pids+=($!)
done
for s in $(seq 0 $((shards - 1))); do wait "${pids[$s]}" || echo "[itc99-eval] hint shard $s failed"; done
echo "[itc99-eval] hints done $(date -Is): $(cat "$E"/hints/validation_*.jsonl | wc -l) problems"
python scripts/eval/hint_arms_eval.py decoder --out "$E" --hints "$E/hints" --labels "$LABELS" --attempts 16 \
    > "$E/decoder.log" 2>&1
echo "[itc99-eval] decoder done $(date -Is)"
python runs/itc99_eval/report.py "$E" > "$E/report.txt"
echo "[itc99-eval] done $(date -Is)"
