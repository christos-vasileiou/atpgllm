#!/bin/bash
# Stage A then Stage B for every encoder (plan: ~/.claude/plans/quirky-swinging-reddy.md, user go 11-18).
# Runs on eng-tamale2 or eng-tamale3 (shared /proj). Arms:
#   GAB, AAB, A2AB, SAB  Stage A (train_stage_a) then Stage B (train_retest --init) then eval
#   G30K                 control: 6-layer GIN from scratch, Stage B recipe for 30,000 steps, then eval
#
#   GPU=1 MODE=full   ARM=GAB  bash runs/stage_ab/run_arm.sh
#   GPU=1 MODE=stageA ARM=SAB  bash runs/stage_ab/run_arm.sh
#   GPU=1 MODE=stageB ARM=G30K bash runs/stage_ab/run_arm.sh
#   MODE=eval ARM=AAB bash runs/stage_ab/run_arm.sh
set -euo pipefail
cd /proj/trela/christos/transformers_atpg/libatpgllm_stage-ab
source /proj/trela/christos/myenv/bin/activate
umask 0002
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 FAULT_SIM_BACKEND=fast
export DATA_PREPROCESSING_ROOT=/proj/trela/christos/transformers_atpg/data_preprocessing_seq-v5
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export OMP_NUM_THREADS="${THREADS:-8}" MKL_NUM_THREADS="${THREADS:-8}"
export PYG_HOME="/var/tmp/pyg_stage_ab_${ARM:-x}_$$"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LABELS=../data/freeset/retest_labels_v5
ROWS=../data/freeset/v5_rows
ARM="${ARM:?set ARM to GAB, AAB, A2AB, SAB or G30K}"
MODE="${MODE:-full}"
DIR="runs/stage_ab/$ARM"
R3S_BASE=/proj/trela/christos/transformers_atpg/libatpgllm_sweep-encoder/runs/sweep_eval/R3S
mkdir -p "$DIR"
case "$ARM" in
    GAB|G30K) ENC=(--encoder gin) ;;
    AAB) ENC=(--encoder sweep) ;;
    A2AB) ENC=(--encoder sweep2) ;;
    SAB) ENC=(--encoder size) ;;
    *) echo "unknown ARM $ARM"; exit 1 ;;
esac
echo "[stage-ab] mode=$MODE arm=$ARM $(hostname) GPU=$CUDA_VISIBLE_DEVICES commit=$(git rev-parse --short HEAD) start=$(date -Is)"

stage_a() {
    python -m atpgllm.graph.scripts.train_stage_a "${ENC[@]}" --state-cells --rows "$ROWS" \
        --steps "${A_STEPS:-10000}" --batch-size 64 --lr 1e-4 --seed 42 --max-rows-per-circuit 2000 \
        --discrepancy definite --eval-every 1000 --out "$DIR/stage_a"
    echo "[stage-ab] stage A done $(date -Is)"
}

stage_b() {
    local init=() steps="${B_STEPS:-20000}"
    if [ "$ARM" = G30K ]; then steps="${B_STEPS:-30000}"; else
        [ -s "$DIR/stage_a/best.pt" ] || { echo "[stage-ab] no $DIR/stage_a/best.pt"; exit 1; }
        init=(--init "$DIR/stage_a/best.pt")
    fi
    python -m atpgllm.graph.scripts.train_retest "${ENC[@]}" "${init[@]}" --labels "$LABELS" --lr 1e-4 \
        --state-cells --text-weight 1 --seed 42 --steps "$steps" --batch-size 64 --max-eval 4000 \
        --eval-every 1000 --out "$DIR/stage_b"
    echo "[stage-ab] stage B done $(date -Is)"
}

run_eval() {
    local ckpt="$DIR/stage_b/best.pt" ev="$DIR/eval" hints="$DIR/stage_b/hints"
    [ -s "$ckpt" ] || { echo "[stage-ab] no $ckpt: Stage B did not finish"; exit 1; }
    mkdir -p "$ev" "$hints/logs"
    [ -s "$ev/rows.jsonl" ] || cp runs/ref/hint_arms_eval/rows.jsonl "$ev/"
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    local shards="${SHARDS:-10}" pids=() shard
    for shard in $(seq 0 $((shards - 1))); do
        PYG_HOME="/var/tmp/pyg_ab_hints_${ARM}_$shard" nice -n 5 python -m atpgllm.graph.scripts.retest_hints \
            --checkpoint "$ckpt" --labels "$LABELS" --split validation --out "$hints" --shards "$shards" \
            --shard "$shard" --device cpu > "$hints/logs/validation_$shard.log" 2>&1 &
        pids+=($!)
    done
    for shard in $(seq 0 $((shards - 1))); do
        wait "${pids[$shard]}" || { echo "[stage-ab] hint shard $shard failed, again"; \
            PYG_HOME="/var/tmp/pyg_ab_hints_${ARM}_$shard" python -m atpgllm.graph.scripts.retest_hints \
            --checkpoint "$ckpt" --labels "$LABELS" --split validation --out "$hints" --shards "$shards" \
            --shard "$shard" --device cpu > "$hints/logs/validation_${shard}_retry.log" 2>&1; }
    done
    echo "[stage-ab] hints done $(date -Is): $(cat "$hints"/validation_*.jsonl | wc -l) problems"
    python scripts/eval/hint_arms_eval.py decoder --out "$ev" --hints "$hints" --labels "$LABELS" --attempts 16
    echo "[stage-ab] decoder done $(date -Is)"
    OMP_NUM_THREADS=8 python scripts/eval/reach_by_hops.py "$ckpt" "$LABELS" --split validation --every 3 \
        --threads 8 --out "$ev/reach_v5.json" --per-problem "$ev/reach_v5_problems.jsonl" > "$ev/reach_v5.log" 2>&1
    echo "[stage-ab] reach done $(date -Is)"
    python scripts/eval/compare_decoders.py --base "$R3S_BASE" --arm "$ev" --rows "$ev/rows.jsonl" \
        --per-problem "$ev/reach_v5_problems.jsonl" --attempts 1 3 8 16 --out "$ev/compare_vs_r3s.json"
    echo "[stage-ab] eval done $(date -Is)"
}

case "$MODE" in
    stageA) stage_a ;;
    stageB) stage_b ;;
    eval) run_eval ;;
    full)
        [ "$ARM" = G30K ] || stage_a
        stage_b
        run_eval ;;
    *) echo "MODE must be stageA, stageB, eval or full"; exit 1 ;;
esac
echo "[stage-ab] done $(date -Is)"
