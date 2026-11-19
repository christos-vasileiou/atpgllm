#!/bin/bash
# Arm S-W: the size encoder with a fault sweep over the view's wiring (user go 11-19).
# Same recipe as the scratch arm S (size-arm runs/sweep_encoder/S): v5 labels, 20,000 steps, batch 64,
# lr 1e-4, state cells, text weight 1, seed 42, from scratch. Only --size-wiring and --view-cap change.
# The side cap stays 64. Design: docs/superpowers/specs/2026-11-19-size-wiring-design.md
#
#   GPU=1 ARM=SW256 bash runs/size_wiring/run_arm.sh            # train then eval (SW256, SW128, SW64, SW32)
#   MODE=eval ARM=SW64 bash runs/size_wiring/run_arm.sh         # eval chain only
#   MODE=evalcap ARM=SW256 CAP=64 bash runs/size_wiring/run_arm.sh   # SW256 evaluated with views capped at 64
set -euo pipefail
cd /proj/trela/christos/transformers_atpg/libatpgllm_size-wiring
source /proj/trela/christos/myenv/bin/activate
umask 0002
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 FAULT_SIM_BACKEND=fast
export DATA_PREPROCESSING_ROOT=/proj/trela/christos/transformers_atpg/data_preprocessing_seq-v5
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export OMP_NUM_THREADS="${THREADS:-8}" MKL_NUM_THREADS="${THREADS:-8}"
export PYG_HOME="/var/tmp/pyg_size_wiring_${ARM:-x}_$$"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LABELS=../data/freeset/retest_labels_v5
ARM="${ARM:?set ARM to SW256, SW128, SW64 or SW32}"
MODE="${MODE:-full}"
case "$ARM" in SW256|SW128|SW64|SW32) TRAIN_CAP="${ARM#SW}" ;; *) echo "unknown ARM $ARM"; exit 1 ;; esac
DIR="runs/size_wiring/$ARM"
R3S_BASE=/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/R3S
mkdir -p "$DIR"
echo "[size-wiring] mode=$MODE arm=$ARM $(hostname) GPU=$CUDA_VISIBLE_DEVICES commit=$(git rev-parse --short HEAD) start=$(date -Is)"

train() {
    python -m atpgllm.graph.scripts.train_retest --encoder size --size-wiring --view-cap "$TRAIN_CAP" \
        --view-side-cap 64 --labels "$LABELS" --lr 1e-4 --state-cells --text-weight 1 --seed 42 \
        --steps "${STEPS:-20000}" --batch-size 64 --max-eval 4000 --eval-every 1000 --out "$DIR/train"
    echo "[size-wiring] train done $(date -Is)"
}

# run_eval <checkpoint> <eval dir> [view cap override]
run_eval() {
    local ckpt=$1 ev=$2 cap=${3:-} hints="$2/hints" capflag=()
    [ -n "$cap" ] && capflag=(--view-cap "$cap")
    [ -s "$ckpt" ] || { echo "[size-wiring] no $ckpt: training did not finish"; exit 1; }
    mkdir -p "$ev" "$hints/logs"
    [ -s "$ev/rows.jsonl" ] || cp /proj/trela/christos/transformers_atpg/libatpgllm_stage-ab/runs/ref/hint_arms_eval/rows.jsonl "$ev/"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    local shards="${SHARDS:-10}" pids=() shard
    for shard in $(seq 0 $((shards - 1))); do
        PYG_HOME="/var/tmp/pyg_sw_hints_$(basename "$ev")_$shard" nice -n 5 python -m atpgllm.graph.scripts.retest_hints \
            --checkpoint "$ckpt" --labels "$LABELS" --split validation --out "$hints" --shards "$shards" \
            --shard "$shard" --device cpu "${capflag[@]}" > "$hints/logs/validation_$shard.log" 2>&1 &
        pids+=($!)
    done
    for shard in $(seq 0 $((shards - 1))); do
        wait "${pids[$shard]}" || { echo "[size-wiring] hint shard $shard failed, again"; \
            PYG_HOME="/var/tmp/pyg_sw_hints_$(basename "$ev")_$shard" python -m atpgllm.graph.scripts.retest_hints \
            --checkpoint "$ckpt" --labels "$LABELS" --split validation --out "$hints" --shards "$shards" \
            --shard "$shard" --device cpu "${capflag[@]}" > "$hints/logs/validation_${shard}_retry.log" 2>&1; }
    done
    echo "[size-wiring] hints done $(date -Is): $(cat "$hints"/validation_*.jsonl | wc -l) problems"
    python scripts/eval/hint_arms_eval.py decoder --out "$ev" --hints "$hints" --labels "$LABELS" --attempts 16
    echo "[size-wiring] decoder done $(date -Is)"
    OMP_NUM_THREADS=8 python scripts/eval/reach_by_hops.py "$ckpt" "$LABELS" --split validation --every 3 \
        --threads 8 "${capflag[@]}" --out "$ev/reach_v5.json" --per-problem "$ev/reach_v5_problems.jsonl" \
        > "$ev/reach_v5.log" 2>&1
    echo "[size-wiring] reach done $(date -Is)"
    python scripts/eval/compare_decoders.py --base "$R3S_BASE" --arm "$ev" --rows "$ev/rows.jsonl" \
        --per-problem "$ev/reach_v5_problems.jsonl" --attempts 1 3 8 16 --out "$ev/compare_vs_r3s.json"
    echo "[size-wiring] eval done $(date -Is)"
}

case "$MODE" in
    train) train ;;
    eval) run_eval "$DIR/train/best.pt" "$DIR/eval" ;;
    evalcap) run_eval "$DIR/train/best.pt" "runs/size_wiring/${ARM}_at${CAP:?set CAP}/eval" "$CAP" ;;
    full) train; run_eval "$DIR/train/best.pt" "$DIR/eval" ;;
    *) echo "MODE must be train, eval, evalcap or full"; exit 1 ;;
esac
echo "[size-wiring] done $(date -Is)"
